
from rdkit import Chem
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processing import (
    n_halogens,
    is_true_peptide,
    exclude_metals,
    repeats_anomalies,
    has_radical,
    has_isotope,
    has_charged_carbon,
    is_oligonucleotide,
    anomaly_checks,
    GLYCOL,
    UNSATU,
    count_units
)


TEST_CASES = [
    # Halogens
    ("halogens", "FC(F)(F)C(F)(F)F", True, "Six fluorines"),
    ("halogens", "FC(F)(F)C(F)F", False, "Five fluorines"),

    # Glycol
    ("glycol", "CCOCCOCCO", True, "Complete glycol motif"),
    ("glycol", "CCOCCO", False, "Shorter ether chain"),

    # Unsaturated
    ("unsaturated", "CC=CC=CC=CC=CC", True, "Four consecutive double bonds"),
    ("unsaturated", "CC=CC=CC=CC", False, "Three consecutive double bonds"),

    # Peptide
    ("peptide", "NCC(=O)NCC(=O)NCC(=O)O", True, "Linear tripeptide"),
    ("peptide", "NCC(=O)NCC(=O)O", False, "Linear dipeptide"),

    # Isotopes
    ("isotope", "[13CH4]", True, "Carbon-13"),
    ("isotope", "C", False, "Natural-abundance carbon"),

    # Charged carbon
    ("charged_carbon", "[CH2-]C", True, "Carbanion"),
    ("charged_carbon", "CC", False, "Neutral alkane"),

    # Radicals
    ("radical", "[CH3]", True, "Methyl radical"),
    ("radical", "C", False, "Methane"),

    # Repetitive heteroatoms
    ("repeats", "COOOOO", True, "Five connected oxygen atoms"),
    ("repeats", "CCO", False, "Ordinary ether"),

    # Too many phosphates
    ("repeats", "OP(=O)(O)OP(=O)(O)OP(=O)(O)OP(=O)(O)O",
     True, "Four connected phosphate groups"),
    ("repeats", "OP(=O)(O)OP(=O)(O)O",
     False, "Two connected phosphate groups"),

    # Long carbon chain
    ("repeats", "CCCCCCCCCCCCCCCCC", True, "17-carbon alkane"),
    ("repeats", "CCCCCCCC", False, "Eight-carbon alkane"),

    # Heteroatom ratio
    ("repeats", "CCOOOOOOOOO", True, "High oxygen-to-carbon ratio"),
    ("repeats", "CCCCCCCCO", False, "Low oxygen-to-carbon ratio"),

    # No carbon
    ("repeats", "O=O", True, "Carbon-free molecule"),

    # No hydrogen
    ("repeats", "O=C=O", True, "Carbon dioxide"),

    # Metals
    ("metals", "[Na+].CCO", True, "Sodium-containing structure"),
    ("metals", "CCO", False, "Metal-free structure"),

    # Boron threshold
    ("metals", "B.B.B.B.B.B.B.B", True, "Eight boron atoms"),
    ("metals", "B.B.B.B.B.B.B", False, "Seven boron atoms"),
]


def run_anomaly_tests(verbose=True):
    """
    Run all individual anomaly checks.

    Returns a DataFrame with:
        check, smiles, description, expected, observed, passed
    """

    check_functions = {
        "halogens": lambda m: n_halogens(m) >= 6,
        "glycol": lambda m: m.HasSubstructMatch(glycol),
        "unsaturated": lambda m: m.HasSubstructMatch(unsatu),
        "peptide": is_true_peptide,
        "isotope": has_isotope,
        "charged_carbon": has_charged_carbon,
        "radical": has_radical,
        "repeats": repeats_anomalies,
        "metals": exclude_metals,
    }

    results = []

    for check, smiles, expected, description in TEST_CASES:

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            results.append({
                "check": check,
                "smiles": smiles,
                "description": description,
                "expected": expected,
                "observed": None,
                "passed": False,
                "error": "Invalid SMILES"
            })
            continue

        try:
            observed = bool(check_functions[check](mol))

            results.append({
                "check": check,
                "smiles": smiles,
                "description": description,
                "expected": expected,
                "observed": observed,
                "passed": observed == expected,
                "error": None
            })

        except Exception as exc:
            results.append({
                "check": check,
                "smiles": smiles,
                "description": description,
                "expected": expected,
                "observed": None,
                "passed": False,
                "error": repr(exc)
            })

    df = pd.DataFrame(results)

    if verbose:
        for check, group in df.groupby("check", sort=False):
            passed = group["passed"].sum()
            total = len(group)

            print(f"\n{check}: {passed}/{total} passed")

            for _, row in group.iterrows():
                status = "PASS" if row["passed"] else "FAIL"
                print(
                    f"  {status}: {row['description']} "
                    f"(expected={row['expected']}, "
                    f"observed={row['observed']})"
                )

                if row["error"]:
                    print(f"       Error: {row['error']}")

        print("\n-----------------------------")
        print(f"TOTAL: {df['passed'].sum()}/{len(df)} passed")
        print("-----------------------------")

    return df


OLIGO_TEST_CASES = [
    {
        "name": "AMP",
        "sequence": "A",
        "smiles": (
            "C1=NC(=C2C(=N1)N(C=N2)[C@H]3"
            "[C@@H]([C@@H]([C@H](O3)COP(=O)(O)O)O)O)N"
        ),
        "expected_units": 1,
        "expected_oligo": False,
    },
    {
        "name": "AA",
        "sequence": "AA",
        "smiles": (
            "C1=NC(=C2C(=N1)N(C=N2)[C@H]3"
            "[C@@H]([C@@H]([C@H](O3)CO)OP(=O)(O)O"
            "C[C@@H]4[C@H]([C@H]([C@@H](O4)"
            "N5C=NC6=C(N=CN=C65)N)O)OP(=O)(O)O)O)N"
        ),
        "expected_units": 2,
        "expected_oligo": False,
    },
    {
        "name": "AAA",
        "sequence": "AAA",
        "smiles": (
            "C1=NC(=C2C(=N1)N(C=N2)C3C(C(C(O3)COP(=O)(O)"
            "OC4C(OC(C4O)N5C=NC6=C(N=CN=C65)N)"
            "COP(=O)(O)OC7C(OC(C7O)N8C=NC9=C(N=CN=C98)N)"
            "CO)O)O)N"
        ),
        "expected_units": 3,
        "expected_oligo": True,
    },
    {
        "name": "AAAA",
        "sequence": "AAAA",
        "smiles": (
            "C1=NC(=C2C(=N1)N(C=N2)[C@H]3[C@@H]([C@@H]"
            "([C@H](O3)COP(=O)(O)O[C@@H]4[C@H]"
            "(O[C@H]([C@@H]4O)N5C=NC6=C(N=CN=C65)N)"
            "COP(=O)(O)O[C@@H]7[C@H](O[C@H]([C@@H]7O)"
            "N8C=NC9=C(N=CN=C98)N)COP(=O)(O)O[C@@H]1"
            "[C@H](O[C@H]([C@@H]1O)N1C=NC2=C(N=CN=C21)N)"
            "CO)O)O)N"
        ),
        "expected_units": 4,
        "expected_oligo": True,
    },
]



def run_oligo_tests(cases=OLIGO_TEST_CASES):
    results = []

    for name, smiles, expected_units, expected_anomaly in cases:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            results.append({
                "name": name,
                "units": None,
                "expected_units": expected_units,
                "observed": None,
                "passed": False,
                "error": "Invalid SMILES"
            })
            continue

        try:
            units = count_units(mol)
            observed = is_oligonucleotide(mol, num=3)

            results.append({
                "name": name,
                "units": units,
                "expected_units": expected_units,
                "observed": observed,
                "expected": expected_anomaly,
                "passed": (
                    units == expected_units
                    and observed == expected_anomaly
                ),
                "error": None
            })

        except Exception as exc:
            results.append({
                "name": name,
                "units": None,
                "expected_units": expected_units,
                "observed": None,
                "passed": False,
                "error": repr(exc)
            })

    return pd.DataFrame(results)


def test_anomaly_pipeline():

    # Isotope check is optional, so it should not fire by default.
    mol = Chem.MolFromSmiles("[13CH4]")
    assert anomaly_checks(mol) is False

    # It should fire when additional checks are enabled.
    assert anomaly_checks(
        mol,
        additional_checks=True
    ) is True

    # It should not fire when explicitly skipped.
    assert anomaly_checks(
        mol,
        additional_checks=True,
        skip=("isotope",)
    ) is False

    # Halogen check is always enabled.
    mol = Chem.MolFromSmiles("FC(F)(F)C(F)(F)F")
    assert anomaly_checks(mol) is True

    # Metal check is optional.
    mol = Chem.MolFromSmiles("[Na+].CCO")
    assert anomaly_checks(mol) is False

    assert anomaly_checks(
        mol,
        additional_checks=True
    ) is True

    # Multiple anomalies: the pipeline should return True.
    mol = Chem.MolFromSmiles("FC(F)(F)C(F)(F)F.[Na+]")
    assert anomaly_checks(
        mol,
        additional_checks=True
    ) is True

    print("All pipeline tests passed!")


test_anomaly_pipeline()