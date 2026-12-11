# =====================================================================
# MAIN COURSE APP
#   Page 1: Lab 1  - Protein retrieval + basic analysis
#   Page 2: Lab 2  - Pairwise alignment (from scratch)
#   Page 3: SECB3103 Assignment 1 - Conservation and connectivity
# Run with:  streamlit run app.py
# =====================================================================

import hashlib
import json
import math
import re
import time
from collections import Counter
from datetime import date
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests
import streamlit as st
from Bio import Entrez
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy.stats import spearmanr

# NOTE: Biopython is used ONLY by Lab 1 (retrieval + basic analysis).
# The alignment algorithms (Lab 2 and Assignment 1) are written from scratch.


# #####################################################################
#                              LAB 1 + LAB 2
# #####################################################################

# ---------------------------------------------------------------- style
LAB_CSS = """
<style>
.stApp { background-color: #ff1493; }
header[data-testid="stHeader"] { background: transparent; }

.block-container {
    max-width: 100% !important;
    padding-top: 4.5rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

h1, h2, h3, p, label { color: white !important; }

.stTextInput input, .stNumberInput input {
    background-color: white !important;
    color: black !important;
}

.stTextArea textarea {
    background-color: white !important;
    color: black !important;
}

.stButton > button {
    background-color: #28a745;
    color: white !important;
    font-weight: bold;
    font-size: 18px;
    border-radius: 10px;
    width: 220px;
    height: 50px;
    border: none;
}
.stButton > button:hover { background-color: #218838; }

[data-testid="stMetricValue"] { color: white !important; }
[data-testid="stMetricLabel"] { color: white !important; }

/* Tabs */
button[data-baseweb="tab"] p { color: white !important; font-size: 18px; }
</style>
"""


def inject_lab_css():
    st.markdown(LAB_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------ Lab 1 functions
def retrieve_data(id):
    Entrez.email = "ftnsyakirah@gmail.com"
    handle = Entrez.efetch(
        db="protein",
        id=id,
        rettype="fasta",
        retmode="text"
    )
    record = SeqIO.read(handle, "fasta")
    return record


def get_basic_analysis(sequence):
    seq_analysis = ProteinAnalysis(str(sequence))
    results = {
        "length": len(sequence),
        "composition": seq_analysis.count_amino_acids(),
        "molecular_weight": seq_analysis.molecular_weight(),
        "isoelectric_point": seq_analysis.isoelectric_point()
    }
    return results


# ------------------------------------------------------------ Lab 2 functions
def clean_sequence(text):
    """Remove FASTA header lines, whitespace and digits; return uppercase."""
    lines = [l for l in text.strip().splitlines() if not l.startswith(">")]
    seq = "".join(lines)
    return "".join(ch for ch in seq if ch.isalpha()).upper()


def align(seq1, seq2, match, mismatch, gap, mode="global"):
    """
    Pairwise alignment with a linear gap penalty.
      mode = "global" -> Needleman-Wunsch
      mode = "local"  -> Smith-Waterman

    Returns: score, aligned1, aligned2, match_line, score_matrix, path (list of (i, j))
    """
    n, m = len(seq1), len(seq2)
    local = (mode == "local")

    H = [[0] * (m + 1) for _ in range(n + 1)]       # score matrix
    P = [[""] * (m + 1) for _ in range(n + 1)]      # pointers: D, U, L, S(top)

    # Initialisation
    if not local:
        for i in range(1, n + 1):
            H[i][0] = i * gap
            P[i][0] = "U"
        for j in range(1, m + 1):
            H[0][j] = j * gap
            P[0][j] = "L"

    # Fill matrix
    best_score, best_pos = 0, (0, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if seq1[i - 1] == seq2[j - 1] else mismatch
            diag = H[i - 1][j - 1] + s
            up = H[i - 1][j] + gap
            left = H[i][j - 1] + gap

            best = max(diag, up, left)
            if local and best <= 0:
                H[i][j] = 0
                P[i][j] = "S"          # stop
            else:
                H[i][j] = best
                # tie-break priority: diagonal > up > left
                if best == diag:
                    P[i][j] = "D"
                elif best == up:
                    P[i][j] = "U"
                else:
                    P[i][j] = "L"

            if local and H[i][j] > best_score:
                best_score, best_pos = H[i][j], (i, j)

    # Starting cell of the traceback
    if local:
        i, j = best_pos
        score = best_score
    else:
        i, j = n, m
        score = H[n][m]

    # Traceback
    a1, a2, mid = [], [], []
    path = []
    while True:
        path.append((i, j))
        if local:
            if H[i][j] == 0:
                break
        else:
            if i == 0 and j == 0:
                break

        d = P[i][j]
        if d == "D":
            a1.append(seq1[i - 1])
            a2.append(seq2[j - 1])
            mid.append("|" if seq1[i - 1] == seq2[j - 1] else " ")
            i, j = i - 1, j - 1
        elif d == "U":
            a1.append(seq1[i - 1])
            a2.append("-")
            mid.append(" ")
            i -= 1
        elif d == "L":
            a1.append("-")
            a2.append(seq2[j - 1])
            mid.append(" ")
            j -= 1
        else:
            break

    a1 = "".join(reversed(a1))
    a2 = "".join(reversed(a2))
    mid = "".join(reversed(mid))
    path.reverse()

    return score, a1, a2, mid, H, path


def matrix_to_styled_df(seq1, seq2, H, path):
    """DataFrame of the score matrix with the backtrace path highlighted."""
    # unique labels are required by pandas Styler
    rows = ["-"] + [f"{c} ({i})" for i, c in enumerate(seq1, 1)]
    cols = ["-"] + [f"{c} ({j})" for j, c in enumerate(seq2, 1)]
    df = pd.DataFrame(H, index=rows, columns=cols)

    path_set = set(path)
    end_cell = path[-1] if path else None

    def highlight(_):
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        for (i, j) in path_set:
            styles.iloc[i, j] = "background-color: #ffe14d; color: black; font-weight: bold;"
        if end_cell:
            styles.iloc[end_cell[0], end_cell[1]] = (
                "background-color: #ff8c00; color: black; font-weight: bold;"
            )
        return styles

    return df.style.apply(highlight, axis=None)


def show_alignment(a1, a2, mid, width=60):
    """Print the alignment in blocks so long sequences don't overflow."""
    blocks = []
    for k in range(0, len(a1), width):
        blocks.append(
            f"Seq1: {a1[k:k + width]}\n"
            f"      {mid[k:k + width]}\n"
            f"Seq2: {a2[k:k + width]}\n"
        )
    st.code("\n".join(blocks), language=None)


def sequence_input(label, key, default):
    """Let the user type a sequence OR fetch it using the Lab 1 retrieval."""
    mode = st.radio(
        f"{label} source",
        ["Type / paste sequence", "Retrieve by UniProt ID (Lab 1)"],
        key=f"{key}_mode",
        horizontal=True
    )

    if mode == "Type / paste sequence":
        return clean_sequence(
            st.text_area(label, value=default, height=130, key=f"{key}_text")
        )

    pid = st.text_input("UniProt ID", value="P04637", key=f"{key}_id")
    if st.button("Retrieve", key=f"{key}_btn"):
        try:
            record = retrieve_data(pid)
            st.session_state[f"{key}_seq"] = str(record.seq)
            st.session_state[f"{key}_desc"] = record.description
        except Exception:
            st.error("❌ Invalid UniProt ID or retrieval failed.")

    seq = st.session_state.get(f"{key}_seq", "")
    if seq:
        st.caption(f"{st.session_state.get(f'{key}_desc', '')} — length {len(seq)}")
    return seq


# ------------------------------------------------------------------ Lab pages
def lab1_page():
    st.write(
        "Retrieve a protein sequence using a UniProt ID and perform basic protein analysis."
    )

    protein_id = st.text_input("Enter UniProt ID", value="P04637")

    if st.button("🔍 Retrieve Protein"):
        try:
            record = retrieve_data(protein_id)
            analysis = get_basic_analysis(record.seq)
            st.success("Protein retrieved successfully! ✅")

            st.subheader("📋 Protein Information")
            st.write("**Name:**", record.name)
            st.write("**Description:**", record.description)
            st.write("**Sequence Length:**", analysis["length"])

            st.subheader("🧬 Protein Sequence")
            st.text_area("Sequence", str(record.seq), height=200)

            st.subheader("📊 Basic Analysis")
            col1, col2, col3 = st.columns(3)
            col1.metric("Length", analysis["length"])
            col2.metric("Molecular Weight", f"{analysis['molecular_weight']:.2f}")
            col3.metric("Isoelectric Point", f"{analysis['isoelectric_point']:.2f}")

            composition_df = pd.DataFrame(
                analysis["composition"].items(),
                columns=["Amino Acid", "Count"]
            )
            st.subheader("🧪 Amino Acid Composition")
            st.dataframe(composition_df, use_container_width=True)

        except Exception:
            st.error("❌ Invalid UniProt ID or retrieval failed.")


def lab2_page():
    st.write(
        "Align two sequences using **Needleman-Wunsch (global)** or "
        "**Smith-Waterman (local)**, implemented from scratch."
    )

    # --- Sequences ---
    c1, c2 = st.columns(2)
    with c1:
        seq1 = sequence_input("Sequence 1", "s1", "GATTACA")
    with c2:
        seq2 = sequence_input("Sequence 2", "s2", "GCATGCU")

    # --- Settings ---
    st.subheader("⚙️ Alignment Settings")
    s1c, s2c, s3c, s4c = st.columns(4)
    mode_label = s1c.selectbox(
        "Alignment type", ["Global (Needleman-Wunsch)", "Local (Smith-Waterman)"]
    )
    match = s2c.number_input("Match score", value=1, step=1)
    mismatch = s3c.number_input("Mismatch score", value=-1, step=1)
    gap = s4c.number_input("Gap score (penalty)", value=-2, step=1)

    mode = "global" if mode_label.startswith("Global") else "local"

    if st.button("▶ Align"):
        if not seq1 or not seq2:
            st.error("❌ Please provide both sequences.")
            return

        score, a1, a2, mid, H, path = align(seq1, seq2, match, mismatch, gap, mode)

        # --- Score + stats ---
        st.subheader("🏆 Alignment Result")
        aligned_len = len(a1)
        matches = mid.count("|")
        gaps = a1.count("-") + a2.count("-")
        identity = (matches / aligned_len * 100) if aligned_len else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Alignment Score", int(score))
        m2.metric("Aligned Length", aligned_len)
        m3.metric("Identity", f"{identity:.1f}%")
        m4.metric("Gaps", gaps)

        # --- Aligned sequences ---
        st.subheader("🧬 Aligned Sequences")
        if aligned_len == 0:
            st.info("No positive-scoring local alignment found.")
        else:
            show_alignment(a1, a2, mid)

        # --- Matrix + backtrace ---
        st.subheader("🧮 Score Matrix with Backtrace Path")
        if len(seq1) > 100 or len(seq2) > 100:
            st.warning(
                "Sequences are long (>100), so the matrix display is skipped "
                "to keep the app responsive. The score and alignment above are still correct."
            )
        else:
            st.caption(
                "🟨 yellow = backtrace path   |   🟧 orange = cell where the traceback ends"
            )
            st.dataframe(matrix_to_styled_df(seq1, seq2, H, path))


# #####################################################################
#                     SECB3103 ASSIGNMENT 1
# #####################################################################

# =====================================================================
# TASK 1 - GET THE DATA
# =====================================================================
STRING_API = "https://string-db.org/api"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"
DATA_DIR = Path("data_raw")

MIN_SCORE = 0.7          # STRING combined score cut-off
N_PARTNERS = 20          # seed + 20 partners = 21 proteins
MIN_SPECIES = 3          # same gene name in at least this many species
MAX_HUMAN_LEN = 1000     # human sequence length limit
SPECIES = {9606: "human", 10090: "mouse", 10116: "rat", 9913: "bovine",
           9031: "chicken", 8355: "xenopus", 7955: "zebrafish", 7227: "fly"}


# ---- disk cache (Task 1.5): raw responses saved with the retrieval date ----
def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _latest_file(name: str):
    files = sorted(DATA_DIR.glob(f"{_safe(name)}__*.json"))
    return files[-1] if files else None


def _cached(name: str, fetch, refresh: bool = False):
    """Return the saved response for `name`; fetch and save it only if there
    is none (or refresh=True). If a refresh fails, fall back to the saved copy."""
    path = _latest_file(name)
    if path and not refresh:
        return json.loads(path.read_text())["response"]
    try:
        response = fetch()
    except Exception:
        if path:
            return json.loads(path.read_text())["response"]
        raise
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / f"{_safe(name)}__{date.today().isoformat()}.json"
    out.write_text(json.dumps({"retrieved": date.today().isoformat(), "response": response}))
    return response


def _retry(call, tries: int = 3):
    for attempt in range(tries):
        try:
            r = call()
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


# ---- Task 1.1 ----
def retrieve_ppi_string(target_protein: str, min_score: float = MIN_SCORE,
                        limit: int = 200, refresh: bool = False) -> pd.DataFrame:
    """Human interaction partners of `target_protein` in STRING, combined score
    >= min_score, highest score first. Columns: partner, combined_score."""
    def fetch():
        return _retry(lambda: requests.get(
            f"{STRING_API}/json/interaction_partners",
            params={"identifiers": target_protein, "species": 9606,
                    "required_score": int(round(min_score * 1000)), "limit": limit,
                    "caller_identity": "SECB3103_assignment1"},
            timeout=60))

    rows = _cached(f"string_partners_{target_protein}", fetch, refresh)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["partner", "combined_score"])
    df = df.rename(columns={"preferredName_B": "partner", "score": "combined_score"})
    df = df[df["combined_score"] >= min_score]
    return (df[["partner", "combined_score"]]
            .drop_duplicates("partner")
            .sort_values("combined_score", ascending=False, kind="stable")
            .reset_index(drop=True))


# ---- Task 1.2 / 1.3 ----
def _norm(name: str) -> str:
    """Case-insensitive gene name; Xenopus laevis homeologs end in .L / .S."""
    n = name.strip().lower()
    return n[:-2] if n.endswith((".l", ".s")) else n


def retrieve_family(gene: str, refresh: bool = False) -> list:
    """Reviewed UniProt entries whose primary gene name equals `gene`, in the
    eight species. Each entry: accession, taxid, species, length, sequence."""
    orgs = " OR ".join(f"organism_id:{t}" for t in SPECIES)
    query = f'(gene:"{gene}") AND (reviewed:true) AND ({orgs})'

    def fetch():
        return _retry(lambda: requests.get(
            UNIPROT_API,
            params={"query": query, "format": "json", "size": 100,
                    "fields": "accession,gene_names,organism_id,length,sequence"},
            timeout=60))

    resp = _cached(f"uniprot_{gene}", fetch, refresh)
    target, family = _norm(gene), []
    for r in resp.get("results", []):
        taxid = r.get("organism", {}).get("taxonId")
        names = {_norm(g["geneName"]["value"]) for g in r.get("genes", []) if "geneName" in g}
        if taxid in SPECIES and target in names:
            seq = r["sequence"]
            family.append({"accession": r["primaryAccession"], "taxid": taxid,
                           "species": SPECIES[taxid], "length": seq["length"],
                           "sequence": seq["value"]})
    return family


def qualifies(family: list):
    """(ok, reason) for the Task 1.2 rule."""
    n_species = len({e["taxid"] for e in family})
    human = [e for e in family if e["taxid"] == 9606]
    if n_species < MIN_SPECIES:
        return False, f"only {n_species} species"
    if not human:
        return False, "no human entry"
    if min(e["length"] for e in human) > MAX_HUMAN_LEN:
        return False, f"human sequence {min(e['length'] for e in human)} aa"
    return True, "ok"


# ---- Task 1.4 ----
def retrieve_interactions(proteins: list, min_score: float = MIN_SCORE,
                          refresh: bool = False) -> pd.DataFrame:
    """All STRING interactions among `proteins` at the cut-off.
    Columns: preferredName_A, preferredName_B, score."""
    def fetch():
        return _retry(lambda: requests.post(
            f"{STRING_API}/json/network",
            data={"identifiers": "\r".join(proteins), "species": 9606,
                  "required_score": int(round(min_score * 1000)),
                  "caller_identity": "SECB3103_assignment1"},
            timeout=60))

    key = "string_network_" + hashlib.sha1("|".join(sorted(proteins)).encode()).hexdigest()[:10]
    df = pd.DataFrame(_cached(key, fetch, refresh))
    cols = ["preferredName_A", "preferredName_B", "score"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df[cols].copy()
    df = df[df["preferredName_A"] != df["preferredName_B"]]
    df["pair"] = df.apply(lambda r: tuple(sorted((r["preferredName_A"], r["preferredName_B"]))), axis=1)
    df = df.sort_values("score", ascending=False).drop_duplicates("pair").drop(columns="pair")
    return df.reset_index(drop=True)


# ---- Task 1 end to end ----
def dataset_path(seed: str):
    files = sorted(DATA_DIR.glob(f"ppi_dataset_{_safe(seed)}_*.json"))
    return files[-1] if files else None


def build_dataset(seed: str, refresh: bool = False, progress=None) -> dict:
    """Pick the 21 proteins, retrieve their families and interactions, and
    save one assembled dataset file (the individual responses are saved too)."""
    say = progress or (lambda msg: None)
    say(f"Getting STRING partners of {seed}...")
    partners = retrieve_ppi_string(seed, refresh=refresh)

    chosen, skipped, families = [], [], {}
    for gene in partners["partner"]:
        if len(chosen) == N_PARTNERS:
            break
        if gene.upper() == seed.upper() or gene in chosen:
            continue
        say(f"Checking {gene} in UniProt ({len(chosen)}/{N_PARTNERS} kept)...")
        fam = retrieve_family(gene, refresh=refresh)
        ok, reason = qualifies(fam)
        if ok:
            chosen.append(gene)
            families[gene] = fam
        else:
            skipped.append({"gene": gene, "reason": reason})

    say(f"Getting the {seed} family...")
    seed_family = retrieve_family(seed, refresh=refresh)
    if not seed_family:
        raise ValueError(f"No reviewed UniProt entries named {seed} were found.")
    proteins = [seed] + chosen
    families = {seed: seed_family, **families}

    say("Getting interactions among the proteins...")
    interactions = retrieve_interactions(proteins, refresh=refresh)

    dataset = {
        "seed": seed,
        "retrieved": date.today().isoformat(),
        "proteins": proteins,
        "skipped": skipped,
        "families": {g: [{"species": e["species"], "accession": e["accession"],
                          "sequence": e["sequence"]} for e in fam]
                     for g, fam in families.items()},
        "interactions": interactions.to_dict("records"),
    }
    if len(chosen) < N_PARTNERS:
        dataset["warning"] = f"Only {len(chosen)} partners passed the filters (wanted {N_PARTNERS})."
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / f"ppi_dataset_{_safe(seed)}_{date.today().isoformat()}.json").write_text(
        json.dumps(dataset))
    return dataset


def run_pipeline(seed: str, refresh: bool = False, progress=None) -> dict:
    """Load the saved dataset for `seed`, or build it (needs network once)."""
    path = dataset_path(seed)
    if path and not refresh:
        return json.loads(path.read_text())
    return build_dataset(seed, refresh=refresh, progress=progress)


# =====================================================================
# TASK 2 - ALIGN AND MEASURE CONSERVATION      TASK 3 - ANALYSE THE NETWORK
# =====================================================================
GAP = "-"

# ----------------------------------------------------------- scoring matrix
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _build_sub_matrix() -> np.ndarray:
    """128x128 lookup indexed by ASCII code; unknown letters score -1."""
    m = np.full((128, 128), -1, dtype=np.int32)
    rows = [list(map(int, r.split())) for r in _BLOSUM62_ROWS.strip().splitlines()]
    for i, a in enumerate(_BLOSUM62_ORDER):
        for j, b in enumerate(_BLOSUM62_ORDER):
            m[ord(a), ord(b)] = rows[i][j]
    return m


_SUB = _build_sub_matrix()


# ------------------------------------------------- own pairwise aligner (NW)
def _fill(a: str, b: str, gap: int) -> np.ndarray:
    """Global alignment score matrix. Rows are vectorised with numpy: the
    'gap in a' (left) dependency is resolved with a running maximum, so each
    row costs O(len(b)) numpy work instead of a Python loop."""
    n, m = len(a), len(b)
    b_codes = np.frombuffer(b.encode("ascii", "replace"), dtype=np.uint8)
    idx = np.arange(m + 1, dtype=np.int32)
    H = np.empty((n + 1, m + 1), dtype=np.int32)
    H[0] = gap * idx
    for i in range(1, n + 1):
        s = _SUB[ord(a[i - 1]) & 127, b_codes & 127]
        t = np.empty(m + 1, dtype=np.int32)
        t[0] = gap * i
        t[1:] = np.maximum(H[i - 1, :-1] + s, H[i - 1, 1:] + gap)
        H[i] = np.maximum.accumulate(t - gap * idx) + gap * idx
    return H


def pairwise_align(a: str, b: str, gap: int = -6):
    """Needleman-Wunsch with BLOSUM62 and a linear gap penalty.
    Returns (aligned_a, aligned_b, score)."""
    H = _fill(a, b, gap)
    i, j = len(a), len(b)
    out_a, out_b = [], []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and H[i, j] == H[i - 1, j - 1] + _SUB[ord(a[i - 1]) & 127, ord(b[j - 1]) & 127]:
            out_a.append(a[i - 1]); out_b.append(b[j - 1]); i -= 1; j -= 1
        elif i > 0 and H[i, j] == H[i - 1, j] + gap:
            out_a.append(a[i - 1]); out_b.append(GAP); i -= 1
        else:
            out_a.append(GAP); out_b.append(b[j - 1]); j -= 1
    return "".join(reversed(out_a)), "".join(reversed(out_b)), int(H[len(a), len(b)])


def _pair_score(a: str, b: str, gap: int) -> int:
    return int(_fill(a, b, gap)[len(a), len(b)])


# ------------------------------------------------------- Task 2.1 build_msa
def _merge_into(rows: list, pair_c: str, pair_s: str) -> list:
    """Add one sequence to the MSA. rows[0] is the centre (with gaps). pair_c
    is the centre as aligned to the new sequence pair_s. Rule: once a gap,
    always a gap - gap columns from either side are kept."""
    C = rows[0]
    out = [[] for _ in rows]
    new = []
    i = j = 0
    while i < len(C) or j < len(pair_c):
        ci = C[i] if i < len(C) else None
        cj = pair_c[j] if j < len(pair_c) else None
        if ci is not None and cj is not None and ((ci == GAP) == (cj == GAP)):
            for r in range(len(rows)):
                out[r].append(rows[r][i])
            new.append(pair_s[j]); i += 1; j += 1
        elif ci == GAP:                      # gap column only in the existing MSA
            for r in range(len(rows)):
                out[r].append(rows[r][i])
            new.append(GAP); i += 1
        else:                                # gap column only in the new pair
            for r in range(len(rows)):
                out[r].append(GAP)
            new.append(pair_s[j]); j += 1
    return ["".join(o) for o in out] + ["".join(new)]


def build_msa(sequences: list, gap: int = -6) -> list:
    """Centre-star multiple sequence alignment.

    1. Score every pair (k(k-1)/2 alignments) and pick the centre = the
       sequence with the highest total score to all others.
    2. Align every other sequence to the centre.
    3. Merge the pairwise alignments with 'once a gap, always a gap'.
    Returns the aligned sequences in the input order, all the same length.
    """
    seqs = [s.upper().replace(GAP, "") for s in sequences]
    k = len(seqs)
    if k == 0:
        return []
    if k == 1:
        return [seqs[0]]

    totals = [0] * k
    for x, y in combinations(range(k), 2):
        sc = _pair_score(seqs[x], seqs[y], gap)
        totals[x] += sc
        totals[y] += sc
    centre = max(range(k), key=lambda t: totals[t])

    rows = [seqs[centre]]
    order = [centre]
    for t in range(k):
        if t == centre:
            continue
        ac, at, _ = pairwise_align(seqs[centre], seqs[t], gap)
        rows = _merge_into(rows, ac, at)
        order.append(t)

    aligned = [None] * k
    for pos, original in enumerate(order):
        aligned[original] = rows[pos]
    return aligned


def build_msa_cached(sequences: list, cache_dir: str = "data_raw/msa_cache", gap: int = -6) -> list:
    """build_msa with an on-disk cache keyed by the sequences, so an alignment
    is never computed twice."""
    key = hashlib.sha1(("|".join(sequences) + f"#{gap}").encode()).hexdigest()
    path = Path(cache_dir) / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    msa = build_msa(sequences, gap)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(msa))
    return msa


# ------------------------------------------------------- Task 2.2 sp_score
def sp_score(alignment: list, match: int = 2, mismatch: int = -1, gap: int = -2) -> int:
    """Sum-of-pairs score: every pair of rows in every column. A residue
    against a gap costs `gap`; gap against gap scores 0."""
    total = 0
    for col in zip(*alignment):
        for x, y in combinations(col, 2):
            if x == GAP and y == GAP:
                continue
            if x == GAP or y == GAP:
                total += gap
            elif x == y:
                total += match
            else:
                total += mismatch
    return total


# -------------------------------------------------- Task 2.3 column_entropy
def column_entropy(column) -> float:
    """Shannon entropy in bits of one column, ignoring gaps."""
    residues = [c.upper() for c in column if c != GAP]
    n = len(residues)
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in Counter(residues).values())


# ------------------------------------------------ Task 2.4 conservation_score
MAX_ENTROPY = math.log2(20)


def column_conservation(alignment: list, max_gap_fraction: float = 0.5) -> list:
    """log2(20) - entropy for each column; NaN where more than 50% gaps."""
    k = len(alignment)
    out = []
    for col in zip(*alignment):
        if col.count(GAP) / k > max_gap_fraction:
            out.append(float("nan"))
        else:
            out.append(MAX_ENTROPY - column_entropy(col))
    return out


def conservation_score(alignment: list) -> float:
    """Family conservation: mean of log2(20) - entropy over columns with at
    most 50% gaps. NaN if no column qualifies."""
    vals = [v for v in column_conservation(alignment) if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


# ------------------------------------------------------- Task 3 the network
def generate_network(dataframe: pd.DataFrame, nodes: list = None) -> nx.Graph:
    """Undirected weighted graph from the STRING interaction table.
    Accepts STRING column names (preferredName_A/B, score) or protein1/2."""
    cols = dataframe.columns
    if {"preferredName_A", "preferredName_B"} <= set(cols):
        a, b = "preferredName_A", "preferredName_B"
    elif {"protein1", "protein2"} <= set(cols):
        a, b = "protein1", "protein2"
    else:
        a, b = cols[0], cols[1]
    score_col = next((c for c in ("score", "combined_score") if c in cols), None)

    G = nx.Graph()
    if nodes:
        G.add_nodes_from(nodes)
    for _, row in dataframe.iterrows():
        u, v = row[a], row[b]
        if u == v:
            continue
        w = float(row[score_col]) if score_col else 1.0
        if G.has_edge(u, v):
            w = max(w, G[u][v]["weight"])
        G.add_edge(u, v, weight=w)
    return G


CENTRALITY_NOTES = {
    "degree": "How many partners a protein has (normalised). The hub measure.",
    "betweenness": "How often a protein lies on shortest paths between others. Bottlenecks.",
    "closeness": "How close a protein is to all others. Quick reach across the network.",
    "eigenvector": "Connected to well-connected proteins. Influence by company kept.",
    "pagerank": "Like eigenvector, but spreads each protein's importance over its partners.",
}


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Five centrality measures for every protein (one row per protein).

    NOTE: check these against Appendix B and swap if your brief names
    different measures. Topology only (edge weights are not used)."""
    G = network_graph
    try:
        eig = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eig = nx.eigenvector_centrality_numpy(G)
    df = pd.DataFrame({
        "degree": nx.degree_centrality(G),
        "betweenness": nx.betweenness_centrality(G),
        "closeness": nx.closeness_centrality(G),
        "eigenvector": eig,
        "pagerank": nx.pagerank(G),
    })
    df.index.name = "protein"
    return df


# =====================================================================
# Put it together: conservation for every family + Spearman
# =====================================================================
def analyse_dataset(dataset: dict) -> dict:
    """Tasks 2 and 3 on a saved dataset. Returns the graph, centralities,
    per-protein conservation and the Spearman table (all five measures)."""
    G = generate_network(pd.DataFrame(dataset["interactions"]), nodes=dataset["proteins"])
    cent = get_centralities(G)
    cons = pd.Series({g: conservation_score(build_msa_cached([e["sequence"] for e in fam]))
                      for g, fam in dataset["families"].items()}, name="conservation")
    df = cent.join(cons).dropna()
    rows = []
    for m in cent.columns:
        rho, p = spearmanr(df[m], df["conservation"])
        rows.append({"measure": m, "rho": rho, "p": p})
    return {"graph": G, "centralities": cent, "conservation": cons,
            "spearman": pd.DataFrame(rows)}


# =====================================================================
# SEED PROTEIN CHOOSER (Barbie pink)
# =====================================================================
# ----------------------------------------------------------------- data
SEEDS = {
    0: "CDK2", 1: "PCNA", 2: "KRAS", 3: "MAPK1", 4: "CASP3",
    5: "SOD1", 6: "RAC1", 7: "RAD51", 8: "BCL2", 9: "GSK3B",
}

# --------------------------------------------------------------- palette
HOT = "#E0218A"      # Barbie hot pink (accent / selected)
PINK = "#FF69B4"     # bubblegum pink
BLUSH = "#FFD6EA"    # borders
PETAL = "#FFF0F7"    # page background
BERRY = "#6B0F45"    # text

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&display=swap');

html, body, [class*="st-"], .stApp {{ font-family: 'Fredoka', sans-serif; }}
.stApp {{ background: {PETAL}; color: {BERRY}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 100%; padding: 4.5rem 3rem 2rem 3rem; }}

.course {{ color: #B86A97; font-weight: 500; font-size: 1rem; margin-bottom: .6rem; }}
.pill {{
  display: inline-block; background: {HOT}; color: #fff; font-weight: 600;
  padding: .3rem 1rem; border-radius: 999px; font-size: .9rem; letter-spacing: .04em;
  box-shadow: 0 3px 0 #A8126A;
}}
h1.title {{ color: {BERRY}; font-weight: 700; font-size: 2.8rem; margin: .7rem 0 .2rem; }}
.sub {{ color: {BERRY}; font-size: 1.15rem; margin-bottom: 1.4rem; }}
.example {{ color: {BERRY}; font-size: 1.05rem; margin-top: 1.4rem; }}
.example b {{ color: {HOT}; }}

/* matric input */
div[data-testid="stTextInput"] input {{
  border: 2px solid {BLUSH}; border-radius: 14px; background: #fff;
  color: {BERRY}; font-family: 'Fredoka', sans-serif; font-size: 1.05rem;
}}
div[data-testid="stTextInput"] input:focus {{ border-color: {HOT}; box-shadow: 0 0 0 3px {BLUSH}; }}

/* tiles = buttons whose key starts with 'tile_' */
div[class*="st-key-tile_"] button {{
  width: 100%; height: 78px; background: #fff; color: {BERRY};
  border: 2px solid {BLUSH}; border-radius: 16px; justify-content: flex-start;
  padding: 0 1.1rem; transition: transform .12s, border-color .12s, background .12s;
}}
div[class*="st-key-tile_"] button p {{ font-size: 1.35rem; font-weight: 700; white-space: pre; }}
div[class*="st-key-tile_"] button:hover {{ border-color: {PINK}; transform: translateY(-2px); color: {BERRY}; }}
div[class*="st-key-tile_"] button:focus-visible {{ outline: 3px solid {HOT}; outline-offset: 2px; }}

/* selected tile */
div[class*="st-key-tilesel_"] button {{
  width: 100%; height: 78px; background: linear-gradient(135deg, {PINK}, {HOT});
  color: #fff; border: 2px solid {HOT}; border-radius: 16px; justify-content: flex-start;
  padding: 0 1.1rem; box-shadow: 0 5px 0 #A8126A;
}}
div[class*="st-key-tilesel_"] button p {{ font-size: 1.35rem; font-weight: 700; white-space: pre; color: #fff; }}
div[class*="st-key-tilesel_"] button:hover {{ color: #fff; border-color: {HOT}; }}

/* primary action */
div[class*="st-key-go"] button {{
  background: {HOT}; color: #fff; border: none; border-radius: 999px;
  padding: .6rem 1.8rem; font-weight: 600; box-shadow: 0 4px 0 #A8126A;
}}
div[class*="st-key-go"] button:hover {{ background: {PINK}; color: #fff; }}
div[class*="st-key-go"] button p {{ font-size: 1.1rem; }}

/* dataframe + alerts */
div[data-testid="stAlert"] {{ border-radius: 14px; }}

/* keep Streamlit's icon font (the Fredoka rule above would turn icons into text) */
span[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded {{
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}}

/* skipped-partners expander */
div[data-testid="stExpander"] details {{
  border: 2px solid {BLUSH}; border-radius: 14px; background: #fff;
}}
div[data-testid="stExpander"] summary p {{ font-size: 1rem; font-weight: 500; color: {BERRY}; }}
</style>
"""


# ----------------------------------------------------------------- page
def _digit_from_matric(matric: str):
    m = re.search(r"(\d)\s*$", matric.strip())
    return int(m.group(1)) if m else None


def render_seed_page(show_partners: bool = True):
    """Draws the chooser and returns the chosen seed gene (or None)."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("seed_digit", None)

    st.markdown('<div class="course">SECB3103 · Assignment 1</div>'
                '<span class="pill">START HERE</span>'
                '<h1 class="title">Choose your seed protein</h1>'
                '<div class="sub">Use the last digit of your matric number.</div>',
                unsafe_allow_html=True)

    # Option A: type the matric number -> digit is picked for you
    matric = st.text_input("Matric number", placeholder="e.g. A18CS0001",
                           label_visibility="collapsed")
    d = _digit_from_matric(matric) if matric else None
    if d is not None:
        st.session_state.seed_digit = d
    elif matric:
        st.warning("Your matric number should end in a digit (0-9).")

    # Option B: click a tile
    selected = st.session_state.seed_digit
    for row in (range(0, 5), range(5, 10)):
        cols = st.columns(5, gap="small")
        for col, digit in zip(cols, row):
            is_sel = digit == selected
            key = f"{'tilesel' if is_sel else 'tile'}_{digit}"
            if col.button(f"{digit}   {SEEDS[digit]}", key=key, use_container_width=True):
                st.session_state.seed_digit = digit
                st.rerun()

    st.markdown('<div class="example">Example: matric number A18CS000<b>1</b> '
                '&nbsp;→&nbsp; seed protein <b>PCNA</b></div>', unsafe_allow_html=True)

    if selected is None:
        return None
    seed = SEEDS[selected]
    st.write("")
    st.success(f"Your seed protein is **{seed}**.")
    if show_partners:
        if st.button(f"Get {seed} partners from STRING", key="go_partners"):
            with st.spinner("Asking STRING for interaction partners..."):
                try:
                    st.session_state.partners = retrieve_ppi_string(seed)
                except Exception as e:  # network down and nothing saved yet
                    st.error(f"Could not reach STRING and no saved copy exists: {e}")
        if "partners" in st.session_state:
            st.dataframe(st.session_state.partners, use_container_width=True, hide_index=True)
    return seed


# =====================================================================
# TASK 5 - THE PAGE
# =====================================================================

INTERPRETATION = ""


# ------------------------------------------------------------ cached work
@st.cache_data(show_spinner=False)
def family_msa(sequences: tuple) -> list:
    """Alignments are also saved to data_raw/msa_cache, so they survive restarts."""
    return build_msa_cached(list(sequences))


@st.cache_data(show_spinner="Aligning the 21 families (saved to disk after the first run)...")
def all_conservation(families_json: str) -> dict:
    families = json.loads(families_json)
    return {g: conservation_score(family_msa(tuple(e["sequence"] for e in entries)))
            for g, entries in families.items()}


# --------------------------------------------------------------- drawing
def draw_network(G: nx.Graph, seed: str):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    pos = nx.spring_layout(G, seed=7, k=0.9)
    sizes = [250 + 120 * G.degree(n) for n in G]
    colors = [HOT if n == seed else PINK for n in G]
    widths = [0.5 + 3 * G[u][v]["weight"] for u, v in G.edges]
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color=BLUSH, alpha=.9)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=colors,
                           edgecolors="white", linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color=BERRY)
    ax.axis("off")
    fig.tight_layout()
    return fig


def alignment_html(labels: list, msa: list, cons: list) -> str:
    """Residues shaded by column conservation (deeper pink = more conserved)."""
    def shade(v):
        if v is None or math.isnan(v):
            return "#eee"
        t = max(0.0, min(1.0, v / MAX_ENTROPY))
        return f"rgb(255,{int(235 - 150 * t)},{int(245 - 105 * t)})"
    rows = []
    for lab, seq in zip(labels, msa):
        cells = "".join(
            f'<span style="background:{shade(c)};color:{"#999" if ch == "-" else BERRY}">{ch}</span>'
            for ch, c in zip(seq, cons))
        rows.append(f'<div><span class="lab">{lab}</span>{cells}</div>')
    css = ("<style>.aln{font-family:monospace;font-size:13px;overflow-x:auto;white-space:nowrap;"
           "padding:8px;border:2px solid #FFD6EA;border-radius:12px;background:#fff}"
           ".aln span{display:inline-block;width:1ch}"
           ".aln .lab{width:24ch;color:#6B0F45;font-weight:600}</style>")
    return css + '<div class="aln">' + "".join(rows) + "</div>"


def _clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ page
def render_ppi_page():
    seed = render_seed_page(show_partners=False)
    if seed is None:
        return
    st.divider()

    # ---- Task 1: load the saved dataset, or build it (network needed once)
    path = dataset_path(seed)
    if path is None:
        st.info(f"No saved data for {seed} yet. Building it needs internet once; "
                "after that the app runs from the saved files.")
        if st.button(f"Build the {seed} dataset", key="go_build"):
            with st.status("Retrieving data from STRING and UniProt...", expanded=True) as status:
                try:
                    run_pipeline(seed, progress=st.write)
                except Exception as e:
                    status.update(label="Retrieval failed", state="error")
                    st.error(f"{e}")
                    return
                status.update(label="Done", state="complete")
            st.rerun()
        return

    data = run_pipeline(seed)           # reads the saved file, no network
    proteins = data["proteins"]
    if data.get("warning"):
        st.warning(data["warning"])
    st.caption(f"Data retrieved {data['retrieved']} and read from disk. "
               f"{len(proteins)} proteins: {seed} plus {len(proteins) - 1} partners.")
    with st.expander("Partners that were skipped, and why"):
        st.dataframe(pd.DataFrame(data["skipped"]), use_container_width=True, hide_index=True)
    if st.button("Refresh data from the web", key="go_refresh"):
        with st.spinner("Re-downloading..."):
            try:
                run_pipeline(seed, refresh=True)
                st.cache_data.clear()
            except Exception as e:
                st.error(f"Could not refresh, kept the saved data: {e}")
            else:
                st.rerun()

    interactions = pd.DataFrame(data["interactions"])
    G = generate_network(interactions, nodes=proteins)
    cent = get_centralities(G)

    t1, t2, t3, t4 = st.tabs(["PPI data", "Centrality", "Conservation", "Analysis"])

    # ---- Task 5.1 PPI data information
    with t1:
        c1, c2 = st.columns(2)
        c1.metric("Nodes", G.number_of_nodes())
        c2.metric("Edges", G.number_of_edges())
        left, right = st.columns(2)
        with left:
            st.dataframe(interactions, use_container_width=True, hide_index=True)
        with right:
            st.pyplot(draw_network(G, seed))
            st.caption("Node size follows the number of partners; edge width follows the STRING score.")

    # ---- Task 5.2 centrality measures
    with t2:
        st.dataframe(cent.style.background_gradient(cmap="RdPu", axis=0).format("{:.3f}"),
                     use_container_width=True)
        measure = st.selectbox("Rank proteins by", list(cent.columns), key="cent_rank")
        st.caption(CENTRALITY_NOTES.get(measure, ""))
        top = cent[measure].sort_values(ascending=False).head(10)[::-1]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh(top.index, top.values, color=[HOT if p == seed else PINK for p in top.index])
        ax.set_xlabel(measure)
        _clean_axes(ax)
        st.pyplot(fig)

    # ---- Task 5.3 conservation of a chosen protein
    with t3:
        gene = st.selectbox("Protein", proteins, key="cons_protein")
        entries = data["families"][gene]
        if len(entries) < 2:
            st.info("This family has a single sequence, so there is nothing to align.")
        else:
            msa = family_msa(tuple(e["sequence"] for e in entries))
            cons = column_conservation(msa)
            labels = [f"{e['species']} {e['accession']}" for e in entries]
            st.markdown(alignment_html(labels, msa, cons), unsafe_allow_html=True)
            st.caption("Deeper pink = more conserved column. Grey = more than 50% gaps "
                       "(left out of the score).")
            st.line_chart(pd.DataFrame({"conservation (bits)": cons}))
            st.metric("Family conservation score", f"{conservation_score(msa):.3f}")

    # ---- Task 5.4 analysis and interpretation
    with t4:
        scores = all_conservation(json.dumps(data["families"], sort_keys=True))
        df = cent.join(pd.Series(scores, name="conservation")).dropna()

        rows = []
        for m in cent.columns:
            rho, p = spearmanr(df[m], df["conservation"])
            rows.append({"measure": m, "Spearman rho": rho, "p-value": p})
        st.subheader("Spearman correlation with conservation")
        st.dataframe(pd.DataFrame(rows).style.format({"Spearman rho": "{:.3f}", "p-value": "{:.3f}"}),
                     use_container_width=True, hide_index=True)

        measure = st.selectbox("Centrality measure for the scatter plot", list(cent.columns),
                               key="scatter_m")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df[measure], df["conservation"], s=70, color=PINK, edgecolor="white")
        for name, row in df.iterrows():
            ax.annotate(name, (row[measure], row["conservation"]), fontsize=7, color=BERRY,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(measure)
        ax.set_ylabel("conservation (bits)")
        _clean_axes(ax)
        st.pyplot(fig)

        st.subheader("Interpretation")
        if not INTERPRETATION:
            st.info("Write your answer (max 200 words) in the INTERPRETATION variable near the "
                    "top of the assignment section in app.py once you have studied the results above.")
        else:
            st.write(INTERPRETATION)
            words = len(INTERPRETATION.split())
            if words > 200:
                st.warning(f"{words} words: shorten it to 200 or fewer.")


# #####################################################################
#                           MAIN COURSE APP
# #####################################################################
# Each page injects its OWN css, so the hot-pink lab theme and the soft
# Barbie-pink assignment theme never fight each other.

def page_lab1():
    inject_lab_css()
    st.title("🧬 Protein Sequence Analyzer 💖")
    st.header("Lab 1: Protein Retrieval")
    lab1_page()


def page_lab2():
    inject_lab_css()
    st.title("🧬 Protein Sequence Analyzer 💖")
    st.header("Lab 2: Pairwise Alignment")
    lab2_page()


def page_assignment1():
    render_ppi_page()       # injects its own CSS and draws its own title


PAGES = {
    "📋 Lab 1: Protein Retrieval": page_lab1,
    "🔬 Lab 2: Pairwise Alignment": page_lab2,
    "🎀 SECB3103 Assignment 1": page_assignment1,
}


def main():
    st.set_page_config(
        page_title="Bioinformatics - Main Course App",
        page_icon="🧬",
        layout="wide"
    )
    choice = st.radio("Go to", list(PAGES), horizontal=True,
                      label_visibility="collapsed", key="main_nav")
    st.divider()
    PAGES[choice]()


if __name__ == "__main__":
    main()