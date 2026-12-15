import dask.dataframe as dd
from dask.distributed import Client, performance_report, LocalCluster
import os
from pathlib import Path
import argparse
import pandas as pd
import logging
from utils import convert_folder
from itertools import combinations


def parse_args():
    parser = argparse.ArgumentParser(description='Count the duplicated SMILES if we remove the stereo information')
    parser.add_argument('-bs', '--blocksize', type=str, help='Block size for dask dataframe. The safest is the default 64MB',  required=False, default='64MB')
    parser.add_argument('-dp','--database_path', type=str, help='The folder path for the database', required=False,
                        default='Molecular_database')
    parser.add_argument('-o','--output_path', type=str, help='The folder path for the output', required=False,
                        default='Molecular_database')
    parser.add_argument('-n','--nostereo', type=str, help='The column name of the non stereo smiles', required=False,
                        default='nostereo_SMILES')
    
    args = parser.parse_args()
    return args.blocksize, args.database_path, args.nostereo, args.output_path


def get_dask_client():
    scheduler_address = os.environ.get("DASK_SCHEDULER_ADDRESS")
    
    if scheduler_address:
        # Something upstream (Slurm job script, ECS task def, k8s manifest, 
        # whatever) already launched a scheduler and told us where it is.
        client = Client(scheduler_address)
        client.wait_for_workers(n_workers=1, timeout=180)
    else:
        # No scheduler was pre-launched — spin one up locally.
        client = Client(LocalCluster())
    
    return client


def compute_internal_duplication(
    db_paths: dict[str, str],
    smiles_cols: str = "nostereo_SMILES",
    block_size: str = '64MB',
):
    """
    Compute internal deduplication statistics for many databases in smaller batches.
    Returns a pandas Series of unique counts and a dict of deduplicated Dask DataFrames.
    """
    counts = {}

    # Convert items to a list so we can slice batches
    db_items = list(db_paths.items())

    for db_id, path in db_items:
        df = dd.read_parquet(path, columns=[smiles_cols], blocksize=block_size)
        # El drop ID nunca debe hacerse en el pairwise
        df_dedup = df.drop_duplicates(subset=smiles_cols)
        unique = df_dedup.map_partitions(len).sum()
        counts[db_id] = unique.compute()

    return pd.Series(counts, name="after_internal_deduplication")


def get_overlap_by_merge(db1: str, db2: str, 
                        db_paths: dict[str, str], 
                        smiles_col: str ="nostereo_SMILES",
                        block_size: str = '64MB'):
    
    df1 = dd.read_parquet(db_paths[db1], columns=[smiles_col], blocksize=block_size).drop_duplicates(subset=smiles_col)
    df2 = dd.read_parquet(db_paths[db2], columns=[smiles_col], blocksize=block_size).drop_duplicates(subset=smiles_col)
    # Concatenar y eliminar duplicados
    combined = dd.read_parquet(db_paths[db1] + db_paths[db2]).drop_duplicates(subset=smiles_col)
    
    # El número de duplicados = (size1 + size2) - tamaño_del_combinado_sin_duplicados
    total_unique = combined.shape[0].compute()
    total_original = df1.shape[0].compute() + df2.shape[0].compute()

    results = total_original - total_unique
    del df1, df2, combined
    
    return results


def get_pairwise_overlaps(
    db_paths: dict[str, str],
    smiles_col: str ="nostereo_SMILES",
    block_size: str = "64MB",
    ):
    
    overlaps={}
    pairs = [sorted(x) for x in combinations(db_paths.keys(), 2)]
    for db1, db2 in pairs:  # run n bacthes at a time
        over = get_overlap_by_merge(db1, db2, db_paths, smiles_col, block_size)
        #if isinstance(over, Path):
        #    overlaps[f"{db1}_{db2}"] = len(pd.read_parquet(over))
        overlaps[f"{db1}_{db2}"] = over
        
    return pd.Series(
        list(overlaps.values()),
        index=overlaps.keys(),
        name="pairswise_overlaps"
    )


def main():
    block_size, database_path, smiles_col, output_path = parse_args()
    
    client = get_dask_client()
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    with performance_report(filename="dask-isomer.html"):
        # Batch size can match #workers if desired, but each DB is processed fully partitioned
        database_path = Path(database_path)
        output_stats = Path(output_path) / "isomer_analysis"
        progress = Path("progress_isomers.txt")
        progress.touch(exist_ok=True)
        hacs = sorted(database_path.glob("HAC_*"), key=lambda x: int(x.name.split("_")[-1]))
            
        logger.info(f"start isomer deduplication: {database_path}")
        for hac_folders in hacs:
            hac = hac_folders.name.split("_")[-1]
        
            if f"HAC {hac} done" in progress.read_text():
                print(f"HAC {hac} already done, skipping.")     
                continue
                
            out_parq = output_stats / hac 
            out_parq.mkdir(parents=True, exist_ok=True)
            
            classified_folders = convert_folder(hac_folders)
            logger.info(f"computing internal stats {hac}")
            internal_counts = compute_internal_duplication(classified_folders, smiles_col, block_size)
            
            logger.info(f"computing database redundancy {hac}")
            overlaps = get_pairwise_overlaps(classified_folders, smiles_col, block_size)
            internal_counts.to_csv(output_stats/hac/"internal_duplication.csv")
            overlaps.to_csv(output_stats/hac/"pairwise_duplication.csv")

            with open(progress, "a") as f:
                f.write(f"HAC {hac} done\n")
                
        for n in ["pairwise_duplication.csv", "internal_duplication.csv"]:
            files = Path(output_stats).glob(f"*/{n}")
            pd.concat({f.parent.name: pd.read_csv(f, index_col=0) for f in files}).to_csv(output_stats/f"total_{n}")     
            
if __name__ == "__main__":
    # Run this if this file is executed from command line but not if is imported as API
    main()