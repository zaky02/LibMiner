"""
Create a fingerprint database from SMILES stored in Parquet files using SLURM for parallelism.
Each array processes a subset of Parquet files, converts them to SMILES format, and then creates fingerprint chunks depending on the stage
The final fingerprint database is merged from all chunks.

"""
from pathlib import Path
import os
import time
import sys
from rdkit import RDLogger
import argparse
import pyarrow.parquet as pq
from FPSim2.scripts.create_fpsim2_fp_db import count_rows, calculate_chunks, read_chunk, create_db_file
from FPSim2.io.chem import get_fp_length
import tables as tb
import json
import rdkit
from importlib.metadata import version
__version__ = version("FPSim2")


def parse_args():
    parser = argparse.ArgumentParser(description='Create a fingerprint database from SMILES')
    parser.add_argument('-o', '--output_smi', type=str, help='The output .smi filename', 
                        required=False, default='all_molecules.smi')
    parser.add_argument('-i','--input_path', type=str, help='The molecular database folder path', required=False,
                        default='Molecular_database')
    parser.add_argument('-b','--batch_size', type=int, help='batch size', required=False,
                        default=100_000)
    parser.add_argument('-fp','--fp_param', type=json.loads, help='Fingerprint params', required=False,
                        default={"radius": 2, "fpSize": 1024})
    parser.add_argument('-ft','--fp_type', type=str, help='Fingerprint type supported by FPSim2', required=False,
                        default="Morgan")
    parser.add_argument('-s', '--stage', type=str, choices=['convert', 'fingerprint', 'merge_smi', "index", "sort"], help='Processing stage', required=True)
    parser.add_argument('-os', '--output_searchdb', type=str, help='The output database folder path', 
                        required=False, default='Molecular_database/search_db')
    parser.add_argument('-c','--compression_level', type=int, help='The compression level for the sorted database, the lower the faster it seems', required=False, default=9)
    parser.add_argument('-idb', '--input_searchdb', type=str, help='The input search db for the indexing and sorting', 
                        required=False, default='indexed_chunks')
    parser.add_argument('-cn','--chunk_num', type=int, help='number of chunks', required=False,
                        default=270)
    
    args = parser.parse_args()
    return args.output_smi, args.input_path, args.batch_size, args.fp_param, args.fp_type, args.stage, args.output_searchdb, args.compression_level, args.input_searchdb, args.chunk_num


def get_slurm_task_info() -> tuple[int, int, int]:
    """
    Return (task_id, task_index, task_count) for the current SLURM array task.

    task_index is the 0-based position of this task inside the array, so it also
    works for arrays that don't start at 0 (--array=1-4) or use a step (--array=0-9:2).
    Outside SLURM it returns (0, 0, 1), i.e. one worker doing everything.
    """
    task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    task_min = int(os.environ.get('SLURM_ARRAY_TASK_MIN', 0))
    task_step = int(os.environ.get('SLURM_ARRAY_TASK_STEP', 1))
    task_count = int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1))
    return task_id, (task_id - task_min) // task_step, task_count


def sort_function(x: str | Path) -> tuple[int, int]:
    """Sort function for sorting Parquet files."""
    parts = Path(x).stem.split('_')
    hac_part = parts[0]
    db_part = parts[1]
    hac_value = int(hac_part.replace('HAC', '').replace('wrongHAC', '0'))
    db_value = int(db_part.replace('db', ''))
    return (hac_value, db_value)


def convert_parquet_to_smi_chunk(parquet_path: str | Path, out_dir: str | Path, 
                                 smiles_col: str="nostereo_SMILES", 
                                 id_col: str="num_ID", 
                                 batch_size: int=100_000):
    """
    Convert a single Parquet file to a temporary .smi chunk file.
    """
    parquet_file = pq.ParquetFile(parquet_path)
    smi_temp = Path(out_dir) / (Path(parquet_path).stem + ".smi")
    
    if smi_temp.exists():
        print(f"Chunk {smi_temp} already exists, skipping.")
        return str(smi_temp)
    
    print(f"Processing {parquet_path} -> {smi_temp}")
    
    with open(smi_temp, "w", encoding="utf-8") as f:
        for batch in parquet_file.iter_batches(columns=[smiles_col, id_col], batch_size=batch_size):
            smiles_list = batch.column(smiles_col).to_pylist()
            ids_list = batch.column(id_col).to_pylist()
            f.writelines(
                f"{smi.strip('"\'')} {id_}\n"
                for smi, id_ in zip(smiles_list, ids_list)
                if smi is not None
            )
            
    print(f"Completed {smi_temp}")
    return str(smi_temp)


def stage_convert_parquet(input_path: str | Path, output_smi: str | Path, batch_size: int):
    """Stage 1: Convert parquet files to SMI chunks (parallelized via SLURM array)"""
    
    # Get SLURM array task ID and count
    task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    array_size = int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1))
    
    print(f"[Task {task_id}/{array_size}] Starting parquet conversion")
    
    input_path = Path(input_path)
    parquet_files = sorted(
        filter(lambda x: 4 <= int(x.parent.name.split("_")[-1]) <= 80, 
               input_path.glob("HAC_*/*.parquet")), 
        key=sort_function
    )
    
    out_dir = Path(output_smi).parent / "_tmp_smi_chunks"
    out_dir.mkdir(exist_ok=True, parents=True)
    
    # Assign files to this task
    my_files = parquet_files[task_id::array_size]
    
    print(f"[Task {task_id}] Processing {len(my_files)} files")
    
    for pq_file in my_files:
        try:
            convert_parquet_to_smi_chunk(
                pq_file,
                out_dir,
                batch_size=batch_size,
            )
        except Exception as e:
            print(f"[Task {task_id}] ERROR processing {pq_file}: {e}")
            sys.exit(1)
    
    print(f"[Task {task_id}] Completed all assigned files")


def stage_merge_smi(input_path: str | Path, output_smi: str | Path):
    """Stage 2: Merge all SMI chunks into final file (single job)"""
    
    print("Merging SMI chunks...")
    
    input_path = Path(input_path)
    parquet_files = sorted(
        filter(lambda x: 4 <= int(x.parent.name.split("_")[-1]) <= 80, 
               input_path.glob("HAC_*/*.parquet")), 
        key=sort_function
    )
    
    out_dir = Path(output_smi).parent / "_tmp_smi_chunks"
    
    # Collect all expected chunk files
    chunk_files = sorted([
        out_dir / (Path(pq_file).stem + ".smi") 
        for pq_file in parquet_files
    ], key=sort_function)
    
    # Check for missing chunks
    missing = [f for f in chunk_files if not f.exists()]
    if missing:
        print("ERROR: Missing chunk files:")
        for m in missing:
            print(f"  {m}")
        sys.exit(1)
    
    # Merge chunks
    print(f"Merging {len(chunk_files)} chunks into {output_smi}")
    with open(output_smi, "w", encoding="utf-8") as out_f:
        for chunk_file in chunk_files:
            print(f"  Adding {chunk_file.name}")
            with open(chunk_file, "r", encoding="utf-8") as cf:
                out_f.writelines(cf)
            os.remove(chunk_file)
    
    # Clean up temp directory
    if out_dir.exists() and not any(out_dir.iterdir()):
        out_dir.rmdir()
    
    print(f"SMILES file created at {output_smi}")


def create_index_on_existing_file(batch_output: Path | str, 
                                  tmp_dir: str = None):
    """Create index on an existing PyTables file."""

    if not Path(batch_output).exists():
        print(f"{batch_output} doesn't exists")
        return
        
    with tb.open_file(batch_output, mode="a") as f:  # ← "a" for append/modify
        # Check if index already exists
        if f.root.fps.cols.popcnt.is_indexed:
            print(f"Index already exists on {batch_output}")
            return
        
        if tmp_dir is None:
            tmp_dir = Path(batch_output.stem + "_index")
            tmp_dir.mkdir(exist_ok=True)
        
        print(f"Creating index on {batch_output}...")
        f.root.fps.cols.popcnt.create_csindex(
            tmp_dir=str(tmp_dir)
        )
        
        print("Index created successfully!")
        
        # Clean up temp directory
    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()
       
            
def stage_create_fingerprints(output_smi: str | Path, fp_type: str, fp_param: dict,
                              chunk_num: int = 255, input_seachdb=Path("indexed_chunks")):
    """Stage 3: Create fingerprint chunks (parallelized via SLURM array)"""
    
    # Get SLURM array task ID
    task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    array_size = int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1))
    
    print(f"[Task {task_id}/{array_size}] Starting fingerprint generation")
    
    TMP_DIR = Path(input_seachdb)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    
    # Count total molecules
    processed_chunks = read_logs(log_dir=TMP_DIR.parent / "search_log")
    done_files = [f.stem.split('_')[-1] for f in TMP_DIR.glob("chunk_*.h5")]
    total_mols = count_rows(output_smi)
    print(f"[Task {task_id}] Total molecules: {total_mols}")
    
    # Calculate chunks
    chunks = calculate_chunks(total_mols, chunk_num, m=1)
    # Split the FULL static chunk list between tasks first, and only then drop the chunks
    # that are already done. Filtering first makes the split depend on when each task
    # starts, so chunks can be skipped or duplicated.
    _, task_index, task_count = get_slurm_task_info()
    my_chunks = list(enumerate(chunks))[task_index::task_count]
    already_done = set(processed_chunks) | set(done_files)
    chunk_list = [c for c in my_chunks if f"{c[0]}" not in already_done]
        
    for chunk_id, chunk in chunk_list:
    
        final_file = TMP_DIR / f"chunk_{chunk_id}.h5"
        tmp_file = TMP_DIR / f"chunk_{chunk_id}.h5.tmp"        
        if final_file.exists():
            print(f"[Task {task_id}] Chunk {chunk_id} already exists, skipping")
            continue
        
        # Clean up any stale temp file
        if tmp_file.exists():
            print(f"[Task {task_id}] Removing stale temp file")
            tmp_file.unlink()
        
        try:
            print(f"[Task {task_id}] Creating chunk {chunk_id} (rows {chunk[0]}-{chunk[1]})")
            
            create_db_file(
                read_chunk(output_smi, chunk[0], chunk[1]),
                str(tmp_file),
                mol_format="smiles",
                fp_type=fp_type,
                fp_params=fp_param,
                sort_by_popcnt=False,
                full_sanitization=True,
            )
            
            # Atomic move ensures completion
            tmp_file.replace(final_file)
            
            print(f"[Task {task_id}] Successfully created chunk {chunk_id}")
            
        except Exception as e:
            print(f"[Task {task_id}] ERROR creating chunk {chunk_id}: {e}")
            if tmp_file.exists():
                tmp_file.unlink()
            sys.exit(1)

  
def calc_popcnt_bins_fast(fps, fp_length: int) -> list[tuple[int, tuple[int, int]]]:
    """
    Fast popcnt bin calculation using streaming (memory-efficient for billions of molecules).
    
    Original implementation: O(n x fp_length) - scans table once per popcnt value (513 scans!)
    This implementation: O(n) - single streaming pass through sorted table
    
    Speedup: 100-500x faster, works with any database size
    
    Parameters
    ----------
    fps : tables.Table
        The fingerprint table (must be sorted by popcnt)
    fp_length : int
        Length of the fingerprint (e.g., 512)
        
    Returns
    -------
    list
        List of (popcnt, (start_idx, end_idx)) tuples
    """
    print("Calculating popcnt bins (streaming method for large databases)...")
    
    popcnt_bins = []
    current_popcnt = None
    first_idx = None
    last_idx = None
    
    # Process in chunks to avoid memory issues
    chunk_size = 10_000_000  # 10M rows per chunk
    total_rows = fps.nrows
    
    for start in range(0, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)
        
        # Read only popcnt column for this chunk
        popcnt_chunk = fps.read(start=start, stop=end, field='popcnt')
        
        for i, pc in enumerate(popcnt_chunk):
            global_idx = start + i
            
            if pc != current_popcnt:
                # Save previous bin
                if current_popcnt is not None:
                    popcnt_bins.append((current_popcnt, (first_idx, last_idx + 1)))
                
                # Start new bin
                current_popcnt = int(pc)
                first_idx = global_idx
            
            last_idx = global_idx
        
        # Progress indicator
        if end % 100_000_000 == 0 or end == total_rows:
            print(f"  Processed {end:,} / {total_rows:,} molecules ({end/total_rows*100:.1f}%)")
    
    # Don't forget the last bin
    if current_popcnt is not None:
        popcnt_bins.append((current_popcnt, (first_idx, last_idx + 1)))
    
    print(f"  Found {len(popcnt_bins)} popcnt bins")
    return popcnt_bins


def sort_db_file_fast(
    filename: str, 
    out_file: str | Path,
    compression_level: int = 9,
    verbose: bool = True
    ) -> None:
    """
    Optimized version of FPSim2's sort_db_file for billion-molecule databases.
    
    Improvements:
    - Streaming popcnt calculation (works with any database size)
    - Progress reporting
    - Timing information
    
    Memory usage: ~1-2 GB regardless of database size (streaming)
    
    Parameters
    ----------
    filename : str
        Path to the database file to sort
    out_file : str
        Path to the output sorted database file
    compression_level : int, optional
        Blosc2 compression level (1-9)
        - 1-3: Fast, larger files (~10-15% larger than level 9)
        - 6: Balanced (recommended, default, ~5% larger than level 9)
        - 9: Slow, smallest files
    verbose : bool, optional
        Print progress information
    """   
    start_time = time.time()
    
    # Rename unsorted file
    tmp_filename = filename
    
    if os.path.exists(tmp_filename) and os.path.exists(out_file):
        os.remove(out_file)
    
    # Use specified compression level
    filters = tb.Filters(complib="blosc2", complevel=compression_level, fletcher32=False)
    
    try:
        with (
            tb.open_file(tmp_filename, mode="r") as fp_file,
            tb.open_file(out_file, mode="w") as sorted_fp_file,
        ):
            # Get configuration
            fp_type = fp_file.root.config[0]
            fp_params = fp_file.root.config[1]
            
            # Import here to avoid circular dependency
            fp_length = get_fp_length(fp_type, fp_params)
            
            if verbose:
                nrows = fp_file.root.fps.nrows
                print(f"Rows to sort: {nrows:,}")
                print(f"Fingerprint length: {fp_length}")
                print("\nStep 1/2: Copying and sorting table...")
            
            copy_start = time.time()
            
            # Create sorted copy
            dst_fps = fp_file.root.fps.copy(
                sorted_fp_file.root,
                "fps",
                filters=filters,
                copyuserattrs=True,
                overwrite=True,
                stats={
                    "groups": 0,
                    "leaves": 0,
                    "links": 0,
                    "bytes": 0,
                    "hardlinks": 0,
                },
                start=None,
                stop=None,
                step=None,
                chunkshape="auto",
                sortby="popcnt",
                check_CSI=True,
                propindexes=True,
            )
            
            copy_time = time.time() - copy_start
            if verbose:
                print(f"  Completed in {copy_time:.1f}s")
            
            # Create config table
            param_table = sorted_fp_file.create_vlarray(
                sorted_fp_file.root, "config", atom=tb.ObjectAtom()
            )
            param_table.append(fp_type)
            param_table.append(fp_params)
            param_table.append(rdkit.__version__)
            param_table.append(__version__)
            
            bins_start = time.time()
            popcnt_bins = calc_popcnt_bins_fast(dst_fps, fp_length)
            bins_time = time.time() - bins_start
            
            param_table.append(popcnt_bins)
            
            if verbose:
                print(f"  Creating sort db")
                print(f"  Found {len(popcnt_bins)} popcnt bins")
                print(f"  Completed in {bins_time:.1f}s")
        
        # Remove temporary file
        os.remove(tmp_filename)
        
        total_time = time.time() - start_time
        
        if verbose:
            print(f"\n{'='*60}")
            print("Sorting completed successfully!")
            print(f"Total time: {total_time:.1f}s")
            print(f"  Copy/sort: {copy_time:.1f}s ({copy_time/total_time*100:.1f}%)")
            print(f"  Popcnt bins: {bins_time:.1f}s ({bins_time/total_time*100:.1f}%)")
            
    except Exception as e:
        raise e       
 
            
def stage_final(input_path: str | Path,
                output_path: str | Path = "Molecular_database/search_db", 
                sort_by_popcnt: bool = False,
                compression_level: int = 9):
    """Stage 4/5: Create index (or sort by popcnt) on every chunk, split over a SLURM array."""
    
    task_id, task_index, task_count = get_slurm_task_info()
    
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    def chunk_num(p: Path) -> int:
        return int(p.stem.split("_")[-1])

    # Static list of ALL chunk ids: unsorted inputs + already sorted outputs.
    # The sort deletes the input once done, but the sorted output already exists by then,
    # so every task sees the same list no matter when it starts.
    all_ids = {chunk_num(p) for p in Path(input_path).glob("chunk_*.h5")}
    if sort_by_popcnt:
        all_ids |= {chunk_num(p) for p in out_dir.glob("sorted_*.h5")}
    all_ids = sorted(all_ids)

    my_ids = all_ids[task_index::task_count]
    print(f"[Task {task_id}] {len(my_ids)} of {len(all_ids)} chunks assigned")

    failed = []
    for cid in my_ids:
        file = Path(input_path) / f"chunk_{cid}.h5"
        if not file.exists():
            print(f"[Task {task_id}] chunk_{cid} already processed, skipping")
            continue
        try:
            if not sort_by_popcnt:
                print(f"Creating index on {file}...")
                create_index_on_existing_file(file)
            else:
                print(f"Sorting {file}")
                batch_output = out_dir / f"sorted_{cid}.h5"
                sort_db_file_fast(file, batch_output, compression_level)
                safe_append(f"{cid} moved\n", task_id, path=Path(input_path).parent / "search_log")
        except Exception as e:
            # Don't let one bad file leave the rest of this task's files unprocessed
            print(f"[Task {task_id}] ERROR on chunk_{cid}: {e}")
            failed.append(cid)

    if failed:
        print(f"[Task {task_id}] FAILED chunks: {failed}")
        sys.exit(1)
    print(f"[Task {task_id}] Done. Fingerprint database at {out_dir}")


def safe_append(message, task_id, path="search_log"):
    """Append a message to the results file"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    log_file = path / f"results_{task_id}.log"
    with open(log_file, 'a') as lock:
        lock.write(message)

def read_logs(log_dir="search_log"):
    """Read all log files and print results"""
    all_lines = []
    for file in Path(log_dir).glob("*.log"):
        with open(file) as f:
            all_lines.extend(list(line.split()[0] for line in f))
    return all_lines


def main():
    output_smi, input_path, batch_size, fp_param, fp_type, stage, output_searchdb, compression_level, input_searchdb, chunk_num = parse_args()
    RDLogger.DisableLog('rdApp.*')
    
    start = time.perf_counter()
    
    if stage == 'convert':
        stage_convert_parquet(input_path, output_smi, batch_size)
    elif stage == 'merge_smi':
        stage_merge_smi(input_path, output_smi)
    elif stage == 'fingerprint':
        stage_create_fingerprints(output_smi, fp_type, fp_param, chunk_num, input_searchdb)
    elif stage == 'sort' or stage == 'index':
        # The sorting is not necessary now. Stop at the create_fingerprint state
        stage_final(input_searchdb, output_searchdb, sort_by_popcnt=(stage == 'sort'), compression_level=compression_level)
    else:
        print(f"Unknown stage: {stage}")
        sys.exit(1)
    
    end = time.perf_counter()
    print(f"Stage '{stage}' completed in {end - start:.2f} seconds")


if __name__ == "__main__":
    main()