from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import json
import time
import argparse

import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit import rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from chembl_structure_pipeline.standardizer import (
    normalize_mol,
    update_mol_valences,
    remove_hs_from_mol,
    kekulize_mol,
    uncharge_mol,
    get_fragment_parent_mol,
    flatten_tartrate_mol,
    cleanup_drawing_mol,
    remove_sgroups_from_mol,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Process SMILES across HPC nodes with PyArrow')
    parser.add_argument('-bs', '--blocksize', type=int, default=50_000,
                        help='Batch size (rows) for streaming reads')
    parser.add_argument('-o', '--output_path', type=str, default='Molecular_database',
                        help='Root output folder for the database')
    parser.add_argument('-c', '--use_cols', nargs='+', default=['ID', 'SMILES'],
                        help='Columns to read from input files')
    parser.add_argument('-db', '--database', type=str, default='db.json',
                        help='JSON file mapping db_id -> file glob pattern(s)')
    parser.add_argument('--max_rows_per_file', type=int, default=1_000_000,
                        help='Max molecules per output Parquet file before rolling to a new file')
    parser.add_argument('--compression', type=str, default='zstd',
                        choices=['none', 'snappy', 'gzip', 'brotli', 'lz4', 'zstd'],
                        help='Parquet compression codec (default: zstd)')
    parser.add_argument('--compression_level', type=int, default=6,
                        help='Parquet compression level (ignored if codec does not support levels, e.g. snappy/none)')
    parser.add_argument('-w', '--workers', type=int,
                        default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 8)),
                        help='Number of CPU worker processes per node')
    parser.add_argument('--task_id', type=int,
                        default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)),
                        help='0-based Slurm array task ID')
    parser.add_argument('--num_tasks', type=int,
                        default=int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1)),
                        help='Total number of Slurm array tasks')
    return parser.parse_args()


# -------------------------
# Chemistry Checks & Patterns
# -------------------------
blocker = rdBase.BlockLogs()

PEPTIDE_SMARTS = "[NX3:1][CX3:2](=[OX1:20])[CX4:4][NX3:5][CX3:6](=[OX1:60])[CX4:7][NX3:8][CX3:9](=[OX1:90])[CX4:10]"
Q = Chem.MolFromSmarts(PEPTIDE_SMARTS)
UNSATU = Chem.MolFromSmarts('[CD2;R0]=[CD2;R0][CD2;R0]=[CD2;R0][CD2;R0]=[CD2;R0][CD2;R0]=[CD2;R0]')
GLYCOL = Chem.MolFromSmarts('CCOCCOCCO')

HALOGENS = {9, 17, 35, 53}


def n_halogens(mol):
    return sum(a.GetAtomicNum() in HALOGENS for a in mol.GetAtoms())


def _amide_cn_bond_not_ring(mol, a_idx, c_idx):
    b = mol.GetBondBetweenAtoms(a_idx, c_idx)
    return (b is not None) and (not b.IsInRing())


def _has_nonring_carbon_on_nonamide_side(mol, carbonyl_c_idx, amide_n_idx):
    c = mol.GetAtomWithIdx(carbonyl_c_idx)
    for nb in c.GetNeighbors():
        nb_idx = nb.GetIdx()
        if nb_idx == amide_n_idx:
            continue
        b = mol.GetBondBetweenAtoms(carbonyl_c_idx, nb_idx)
        if b is None:
            continue
        if nb.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
            continue
        if nb.GetAtomicNum() == 6 and (not nb.IsInRing()) and (not b.IsInRing()):
            return True
    return False


def is_true_peptide(mol: Chem.Mol) -> bool:
    for match in mol.GetSubstructMatches(Q):
        mapnum_to_idx = {}
        for q_atom, tgt_idx in zip(Q.GetAtoms(), match):
            amap = q_atom.GetAtomMapNum()
            if amap:
                mapnum_to_idx[amap] = tgt_idx

        n1, c1 = mapnum_to_idx[1], mapnum_to_idx[2]
        n2, c2 = mapnum_to_idx[4], mapnum_to_idx[5]
        n3, c3 = mapnum_to_idx[7], mapnum_to_idx[8]

        if any(mol.GetAtomWithIdx(idx).IsInRing() for idx in match):
            continue

        if not (_amide_cn_bond_not_ring(mol, n1, c1) and
                _amide_cn_bond_not_ring(mol, n2, c2) and
                _amide_cn_bond_not_ring(mol, n3, c3)):
            continue

        if not (_has_nonring_carbon_on_nonamide_side(mol, c1, n1) and
                _has_nonring_carbon_on_nonamide_side(mol, c2, n2) and
                _has_nonring_carbon_on_nonamide_side(mol, c3, n3)):
            continue

        return True

    return False


METAL_LIST = {
    'He', 'Li', 'Be', 'Ne', 'Na', 'Mg', 'Al', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
    'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
    'Rg', 'Cn', 'Fl', 'Lv', 'Ts', 'Og', 'Si'
}


def exclude_metals(mol):
    metallic = False
    boron_count = 0
    for atom in mol.GetAtoms():
        a_type = atom.GetSymbol()
        if a_type in METAL_LIST:
            metallic = True
        elif a_type == "B":
            boron_count += 1
    return metallic or (boron_count > 7)


HETERO_ATOMIC_NUMBERS = [
    8,   # O
    9,   # F
    14,  # Si
    15,  # P
    16,  # S
    17,  # Cl
    35,  # Br
    53,  # I
]
PAT_REPETITIVE_HETERO = [
    Chem.MolFromSmarts("~".join([f"[#{n};!a]"] * 5))
    for n in HETERO_ATOMIC_NUMBERS
]
PAT_REPETITIVE_HETERO.append(Chem.MolFromSmarts("~".join(["[#7;!a]"] * 6)))
PAT_TOO_MANY_PHOSPHATES = Chem.MolFromSmarts("[#15]~[#8]~[#15]~[#8]~[#15]~[#8]~[#15]")
PAT_LONG_C_CHAIN = Chem.MolFromSmarts("~".join(["[#6;!R;D2]"] * 15))
CHARGED_CARBON = Chem.MolFromSmarts('[#6+,#6-]')


def has_charged_carbon(mol):
    return mol.HasSubstructMatch(CHARGED_CARBON)


def repeats_anomalies(mol, max_hetero_ratio=3.0):
    num_heavy = mol.GetNumHeavyAtoms()
    num_carbons = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)

    if num_carbons == 0:
        return True

    num_hetero = num_heavy - num_carbons
    if num_heavy > 8 and (num_hetero / num_carbons) > max_hetero_ratio:
        return True

    if sum(a.GetTotalNumHs() for a in mol.GetAtoms()) == 0:
        return True

    for pattern in PAT_REPETITIVE_HETERO:
        if mol.HasSubstructMatch(pattern):
            return True

    if mol.HasSubstructMatch(PAT_TOO_MANY_PHOSPHATES):
        return True

    if mol.HasSubstructMatch(PAT_LONG_C_CHAIN):
        return True

    return False


def has_radical(mol):
    return any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())


UNIT_5P = Chem.MolFromSmarts('[n]-[C;R]1-[O;R]-[C;R](-[CH2]-[O]-[P])-[C;R](-[O])-[C;R]1')
UNIT_3P = Chem.MolFromSmarts('[n]-[C;R]1-[O;R]-[C;R](-[CH2]-[O])-[C;R](-[O]-[P])-[C;R]1')


def count_units(mol):
    return len({x[1] for p in (UNIT_5P, UNIT_3P) for x in mol.GetSubstructMatches(p)})


def is_oligonucleotide(mol, num=3):
    return count_units(mol) >= num


def has_isotope(mol):
    return any(a.GetIsotope() != 0 for a in mol.GetAtoms())


CHECKS = [
    ('isotope', has_isotope, False),
    ('radical', has_radical, False),
    ('metals', exclude_metals, False),
    ('halogens', lambda m: n_halogens(m) >= 6, True),
    ('charged_carbon', has_charged_carbon, False),
    ('glycol', lambda m: m.HasSubstructMatch(GLYCOL), True),
    ('unsaturated', lambda m: m.HasSubstructMatch(UNSATU), True),
    ('repeats', repeats_anomalies, False),
    ('oligonucleotide', is_oligonucleotide, True),
    ('peptide', is_true_peptide, True),
]


def anomaly_checks(mol, additional_checks=False, skip=()):
    for name, fn, always in CHECKS:
        if name in skip or not (always or additional_checks):
            continue
        if fn(mol):
            return True
    return False


# -------------------------
# Transforms
# -------------------------
ANION_PATT = Chem.MolFromSmarts('[O-,S-;X1;!$([*-]~[*+])]')
CATION_PATT = Chem.MolFromSmarts('[N+,n+;!H0;!$([#7+]~[O-])]')


def neutralize_protonation(mol, return_mol=True, remove_H=False, neutralize_amines=False):
    if remove_H:
        mol = remove_hs_from_mol(mol)
        
    rwmol = Chem.RWMol(mol)
    anion_idxs = {m[0] for m in rwmol.GetSubstructMatches(ANION_PATT)}
    cation_idxs = (
        {m[0] for m in rwmol.GetSubstructMatches(CATION_PATT)}
        if neutralize_amines
        else set()
    )

    new_hs = {i: rwmol.GetAtomWithIdx(i).GetTotalNumHs() + 1 for i in anion_idxs}
    new_hs.update({i: rwmol.GetAtomWithIdx(i).GetTotalNumHs() - 1 for i in cation_idxs})

    for idx in anion_idxs | cation_idxs:
        a = rwmol.GetAtomWithIdx(idx)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(new_hs[idx])
        a.SetNoImplicit(True)

    out = rwmol.GetMol()
    Chem.SanitizeMol(out)
    return out if return_mol else Chem.MolToSmiles(out)


#METAL_DISCONNECTOR = rdMolStandardize.MetalDisconnector()
TAUTOMER_PARAMS = rdMolStandardize.CleanupParameters()
TAUTOMER_PARAMS.maxTautomers = 500
TAUTOMER_PARAMS.maxTransforms = 500
TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator(TAUTOMER_PARAMS)
LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()


def standardize_mol(m):
    #m = METAL_DISCONNECTOR.Disconnect(m)
    if len(Chem.GetMolFrags(m)) > 1:
        m, _ = get_fragment_parent_mol(m, neutralize=True, check_exclusion=False)
        m = LARGEST_FRAGMENT.choose(m)
    m = update_mol_valences(m)
    m = remove_sgroups_from_mol(m)
    m = kekulize_mol(m)
    m = remove_hs_from_mol(m)
    m = normalize_mol(m)
    m = uncharge_mol(m)
    m = flatten_tartrate_mol(m)
    m = cleanup_drawing_mol(m)
    m = neutralize_protonation(m, neutralize_amines=True)
    m = TAUTOMER_ENUMERATOR.Canonicalize(m)
    return m


def normalize_smiles(smi: str, checks: bool = False):
    if not smi or not isinstance(smi, str):
        return None, None, None, 0
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or anomaly_checks(mol, checks):
            return None, None, None, 0

        mol = standardize_mol(mol)
        Chem.SanitizeMol(mol)

        sma = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        nostereo = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        keys = Chem.MolToInchiKey(mol)[:25]
        hac = mol.GetNumHeavyAtoms()

        return sma, nostereo, keys, hac
    except Exception:
        return None, None, None, 0


# -------------------------
# File Discovery & Validation
# -------------------------
def collect_valid_files(patterns: str | list[str], db_id: str, use_cols: tuple[str], task_id: int) -> list[Path]:
    """Expand glob patterns, validate columns, and return deterministically sorted files."""
    if isinstance(patterns, str):
        patterns = [patterns]

    all_files = []
    for pattern in patterns:
        all_files.extend(Path().glob(str(pattern)))

    all_files = sorted(
        {p for p in all_files if p.is_file() and p.suffix.lower() in (".csv", ".parquet")},
        key=lambda p: p.as_posix(),
    )

    wrong_files = []
    right_files = []
    for f in all_files:
        try:
            if f.suffix.lower() == ".csv":
                cols = pv.open_csv(f, read_options=pv.ReadOptions(block_size=65_536)).schema.names
            else:
                cols = pq.ParquetFile(f).schema.names

            if not all(c in cols for c in use_cols):
                wrong_files.append(f"{f}\n")
                continue
        except Exception as e:
            print(f"[Task {task_id}] Error reading header of {f}: {e}")
            wrong_files.append(f"{f}\n")
            continue

        right_files.append(f)

    if wrong_files and task_id == 0:
        with open(f"wrong_{db_id}.txt", "w", encoding="utf-8") as wrong:
            wrong.writelines(wrong_files)

    return right_files


def build_work_units(files: list[Path]) -> list[tuple[int, Path, int | None]]:
    """
    Break files into independent work units so both small (2-3 files) and large
    (thousands of files) databases parallelize across all nodes and cores.
    Returns a deterministic list of (file_idx, file_path, row_group_idx_or_None).
    """
    units = []
    for file_idx, f in enumerate(files):
        if f.suffix.lower() == ".parquet":
            num_rg = pq.ParquetFile(f).num_row_groups
            for rg_idx in range(num_rg):
                units.append((file_idx, f, rg_idx))
        else:
            units.append((file_idx, f, None))
    return units

# -------------------------
# Rolling Parquet Writer & Worker
# -------------------------
OUTPUT_SCHEMA = pa.schema([
    ("ID", pa.string()),
    ("SMILES", pa.string()),
    ("db_id", pa.string()),
    ("nostereo_SMILES", pa.string()),
    ("inch_key", pa.string()),
])

def _init_worker():
    rdBase.DisableLog("rdApp.*")


def _iter_unit_batches(file_path: Path, rg_idx: int | None, use_cols: list[str], batch_size: int):
    if rg_idx is not None:
        pf = pq.ParquetFile(file_path)
        yield from pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx], columns=use_cols)
    else:
        reader = pv.open_csv(
            file_path,
            read_options=pv.ReadOptions(block_size=64 * 1024 * 1024),
            convert_options=pv.ConvertOptions(include_columns=use_cols),
        )
        yield from reader
        
        
def _resolve_cols(use_cols: list[str] | tuple[str, ...]) -> tuple[str, list[str]]:
    """Find the SMILES column and return (smi_col, extra_passthrough_cols)."""
    smi_candidates = [c for c in use_cols if c.upper() == "SMILES"]
    if len(smi_candidates) != 1:
        raise ValueError(f"Expected exactly one 'SMILES' column in use_cols, got: {use_cols}")
    smi_col = smi_candidates[0]
    extra_cols = [c for c in use_cols if c != smi_col]
    return smi_col, extra_cols


def _build_output_schema(extra_cols: list[str]) -> pa.Schema:
    """Build Parquet schema with SMILES, standardized fields, and any extra passthrough columns."""
    fields = [
        pa.field(col, pa.string()) for col in extra_cols
    ] + [
        pa.field("SMILES", pa.string()),
        pa.field("db_id", pa.string()),
        pa.field("nostereo_SMILES", pa.string()),
        pa.field("inch_key", pa.string()),
    ]
    return pa.schema(fields)


LEVEL_SUPPORTED_CODECS = {"gzip", "brotli", "zstd"}


LEVEL_SUPPORTED_CODECS = {"gzip", "brotli", "zstd"}


class RollingHACWriter:
    """
    Holds one open `.tmp` Parquet file per HAC inside `<output_root>/HAC_<N>/`
    until `_commit_progress()` closes and atomically renames all of them to `.parquet`.
    """
    def __init__(
        self,
        output_root: Path,
        worker_tag: str,
        schema: pa.Schema,
        compression: str = "zstd",
        compression_level: int | None = 6,
    ):
        self.output_root = output_root
        self.worker_tag = worker_tag
        self.schema = schema
        self.compression = compression
        self.compression_level = (
            compression_level if compression.lower() in LEVEL_SUPPORTED_CODECS else None
        )
        self.writers: dict[int, pq.ParquetWriter] = {}
        self.tmp_paths: dict[int, Path] = {}
        self.final_paths: dict[int, Path] = {}
        self.part_nums: dict[int, int] = self._discover_next_part_nums()

    def _discover_next_part_nums(self) -> dict[int, int]:
        """On restart, resume from the next part index so existing files are never overwritten."""
        next_parts = defaultdict(int)
        for existing in self.output_root.glob(f"HAC_*/{self.worker_tag}_part*.parquet"):
            try:
                hac = int(existing.parent.name.split("_")[1])
                part_str = existing.stem.split("_part")[1]
                next_parts[hac] = max(next_parts[hac], int(part_str) + 1)
            except (IndexError, ValueError):
                continue
        return next_parts

    def _open_new_part(self, hac: int):
        hac_dir = self.output_root / f"HAC_{hac}"
        hac_dir.mkdir(parents=True, exist_ok=True)
        part_idx = self.part_nums[hac]
        final_path = hac_dir / f"{self.worker_tag}_part{part_idx:04d}.parquet"
        tmp_path = hac_dir / f"{self.worker_tag}_part{part_idx:04d}.parquet.tmp"

        self.writers[hac] = pq.ParquetWriter(
            tmp_path,
            self.schema,
            compression=self.compression,
            compression_level=self.compression_level,
            use_dictionary=["db_id"],
        )
        self.tmp_paths[hac] = tmp_path
        self.final_paths[hac] = final_path

    def write_bucket(self, hac: int, cols: dict[str, list]):
        if not cols["SMILES"]:
            return
        if hac not in self.writers:
            self._open_new_part(hac)
        table = pa.Table.from_pydict(cols, schema=self.schema)
        self.writers[hac].write_table(table)

    def close_all(self):
        for hac in list(self.writers.keys()):
            writer = self.writers.pop(hac)
            writer.close()
            tmp_path = self.tmp_paths.pop(hac)
            final_path = self.final_paths.pop(hac)
            tmp_path.replace(final_path)
            self.part_nums[hac] += 1


def _process_worker_chunk(
    db_id: str,
    task_id: int,
    worker_idx: int,
    units: list[tuple[int, Path, int | None]],
    output_root: Path,
    group_id: str,
    run_checks: bool,
    use_cols: list[str],
    batch_size: int,
    max_rows_per_file: int,
    ckpt_path: Path,
    compression: str = "zstd",
    compression_level: int | None = 6,
    flush_threshold: int = 250_000,
) -> int:
    """
    Process a worker's assigned units, writing directly into `<output_root>/HAC_<N>/`
    with filenames prefixed by `{db_id}_task{task_id:04d}_w{worker_idx:02d}_part{XXXX}.parquet`.
    """
    worker_tag = f"{db_id}_task{task_id:04d}_w{worker_idx:02d}"
    effective_flush = min(flush_threshold, max_rows_per_file)

    # Clean up any uncommitted .tmp files left behind by a prior crash/timeout
    for stale_tmp in output_root.glob(f"HAC_*/{worker_tag}_part*.parquet.tmp"):
        stale_tmp.unlink()

    smi_col, extra_cols = _resolve_cols(use_cols)
    schema = _build_output_schema(extra_cols)
    all_out_cols = [*extra_cols, "SMILES", "db_id", "nostereo_SMILES", "inch_key"]

    buckets = defaultdict(lambda: {c: [] for c in all_out_cols})
    rolling_writer = RollingHACWriter(
        output_root,
        worker_tag,
        schema,
        compression=compression,
        compression_level=compression_level,
    )
    buffered_rows = 0
    rows_since_commit = 0
    total_valid = 0
    pending_ckpts: list[str] = []

    def _flush_buffers():
        nonlocal buffered_rows
        for hac, cols in buckets.items():
            if cols["SMILES"]:
                rolling_writer.write_bucket(hac, cols)
                for lst in cols.values():
                    lst.clear()
        buffered_rows = 0

    def _commit_progress():
        nonlocal rows_since_commit
        _flush_buffers()
        rolling_writer.close_all()
        rows_since_commit = 0
        if pending_ckpts:
            with open(ckpt_path, "a", encoding="utf-8") as f:
                f.write("\n".join(pending_ckpts) + "\n")
            pending_ckpts.clear()

    try:
        for _, file_path, rg_idx in units:
            rg_label = f"rg{rg_idx:04d}" if rg_idx is not None else "csv"

            for batch in _iter_unit_batches(file_path, rg_idx, use_cols, batch_size):
                smis = batch[smi_col].to_pylist()
                extra_lists = {c: batch[c].to_pylist() for c in extra_cols}

                for row_idx, raw_smi in enumerate(smis):
                    if not raw_smi:
                        continue
                    sma, nostereo, key, hac = normalize_smiles(raw_smi, checks=run_checks)
                    if sma is not None and nostereo is not None:
                        b = buckets[hac]
                        for c in extra_cols:
                            val = extra_lists[c][row_idx]
                            b[c].append("" if val is None else str(val))
                        b["SMILES"].append(sma)
                        b["db_id"].append(group_id)
                        b["nostereo_SMILES"].append(nostereo)
                        b["inch_key"].append(key)
                        buffered_rows += 1
                        rows_since_commit += 1
                        total_valid += 1

                if buffered_rows >= effective_flush:
                    _flush_buffers()

            pending_ckpts.append(f"DONE | {file_path} | {rg_label}")

            if rows_since_commit >= max_rows_per_file:
                _commit_progress()

        _commit_progress()
    except Exception:
        rolling_writer.close_all()
        raise

    return total_valid

# -------------------------
# Database Orchestration
# -------------------------
def write_db_by_hac(
    db_id: str,
    files: list[Path],
    output_folder: Path,
    blocksize: int = 50_000,
    use_cols: tuple[str] = ("ID", "SMILES"),
    commercial=("001", "002", "003", "006", "011", "014"),
    max_rows_per_file: int = 1_000_000,
    compression: str = "zstd",
    compression_level: int | None = 6,
    max_workers: int = 8,
    task_id: int = 0,
    num_tasks: int = 1,
) -> None:
    if not files:
        print(f"[Task {task_id}/{num_tasks}] ⚠️ No valid files for DB {db_id}, skipping.")
        return

    output_root = Path(output_folder)
    output_root.mkdir(parents=True, exist_ok=True)

    # Keep checkpoints isolated per db_id outside the HAC_* data folders
    ckpt_dir = output_root / "_checkpoints" / db_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    completed_units = set()
    for ckpt_file in ckpt_dir.glob("checkpoint_task_*.txt"):
        completed_units.update(ckpt_file.read_text(encoding="utf-8").splitlines())

    all_units = build_work_units(files)
    remaining_units = [
        (f_idx, f_path, rg_idx)
        for (f_idx, f_path, rg_idx) in all_units
        if f"DONE | {f_path} | {'rg' + f'{rg_idx:04d}' if rg_idx is not None else 'csv'}" not in completed_units
    ]

    if not remaining_units:
        print(f"[Task {task_id}/{num_tasks}] DB {db_id} already 100% completed ({len(all_units)} units).")
        return

    my_units = remaining_units[task_id::num_tasks]
    if not my_units:
        print(f"[Task {task_id}/{num_tasks}] No remaining units assigned for DB {db_id}.")
        return

    group_id = db_id.split("_")[0] if "_" in db_id else db_id
    run_checks = group_id not in commercial

    n_workers = min(max_workers, len(my_units))
    worker_chunks = [my_units[i::n_workers] for i in range(n_workers)]
    total_written = 0

    print(
        f"[Task {task_id}/{num_tasks}] DB {db_id}: processing {len(my_units)}/{len(remaining_units)} "
        f"remaining units across {n_workers} workers..."
    )

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        futures = [
            pool.submit(
                _process_worker_chunk,
                db_id,
                task_id,
                idx,
                chunk,
                output_root,
                group_id,
                run_checks,
                list(use_cols),
                blocksize,
                max_rows_per_file,
                ckpt_dir / f"checkpoint_task_{task_id:04d}_w{idx:02d}.txt",
                compression,
                compression_level,
            )
            for idx, chunk in enumerate(worker_chunks)
        ]
        for fut in as_completed(futures):
            total_written += fut.result()

    print(f"[Task {task_id}/{num_tasks}] DB {db_id} batch done ({total_written:,} molecules written).")
    

def main():
    args = parse_args()

    if args.task_id >= args.num_tasks or args.task_id < 0:
        raise ValueError(f"Invalid task_id={args.task_id} for num_tasks={args.num_tasks}")

    start = time.perf_counter()
    base_db_map = json.loads(Path(args.database).read_text(encoding="utf-8"))
    out_path = Path(args.output_path)
    out_path.mkdir(parents=True, exist_ok=True)

    for db_id, patterns in base_db_map.items():
        db_start = time.perf_counter()
        valid_files = collect_valid_files(patterns, db_id, tuple(args.use_cols), args.task_id)
        write_db_by_hac(
            db_id=db_id,
            files=valid_files,
            output_folder=out_path,
            blocksize=args.blocksize,
            use_cols=tuple(args.use_cols),
            max_rows_per_file=args.max_rows_per_file,
            compression=args.compression,
            compression_level=args.compression_level,
            max_workers=args.workers,
            task_id=args.task_id,
            num_tasks=args.num_tasks,
        )
        print(f"[Task {args.task_id}/{args.num_tasks}] Finished {db_id} in {time.perf_counter() - db_start:.2f}s")

    print(f"[Task {args.task_id}/{args.num_tasks}] All databases completed in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()