"""Zero-shot m6A prediction in mammals the model has never seen, against an independent nanopore atlas.

Source: Zhang X et al. 2026, Nucleic Acids Res 54(10), doi 10.1093/nar/gkag544 -- single-base m6A from
Nanopore direct RNA sequencing (m6Anet 2.0.2, HCT116_RNA002 model) in liver, kidney and brain of 21 mammals.
Supplementary Tables S5-S25 list the called sites per species and tissue: transcript, transcript_site (0-based),
n_reads, probability_modified, kmer (the 5-mer centred on the A), mod_ratio.

Design, fixed before any score was looked at:

  species     the eleven whose transcripts are Ensembl IDs, so their sequences can be fetched. Six the model has
              never seen (dog, donkey, horse, cat, crab-eating macaque, sheep), two seen but with no m6A pair
              (cow, rabbit) and three with an m6A pair of their own (mouse, rat, pig).
  positives   the union of called sites over the three tissues.
  negatives   A positions in the SAME transcripts whose 5-mer is IDENTICAL to a positive's, and which were not
              called in any tissue -- up to 5 per positive, the benchmark's own ratio. Matching the 5-mer means a
              scorer that reads only the DRACH motif scores exactly 0.5: anything above it is information
              beyond the motif. "Not called" includes sites with too few reads to be tested; that is noise in the
              negatives and it can only pull the AUROC down.
  input       201 nt of TRANSCRIPT centred on the A, padded with N at the transcript ends. The model was trained
              on genomic windows, so near an exon junction the input differs from training -- stated, not hidden.
  sanity      the transcript's own 5-mer at transcript_site must equal the table's kmer; pairs that do not match
              mean a release mismatch and are dropped and counted.
  scoring     panrm_train.py --score_seqs with --score_levels glob,mod (zero-shot: no species, no pair level) for
              every species; and the species' own head as well where it has an m6A pair.

usage: python -I scripts/zeroshot_mammals.py build <tables_dir> <cdna_dir> <out_dir>
       python -I scripts/zeroshot_mammals.py analyse <out_dir>
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PREFIX = {"ENSCAFT": ("dog", "Canis_lupus_familiaris", None), "ENSEAST": ("donkey", "Equus_asinus", None),
          "ENSECAT": ("horse", "Equus_caballus", None), "ENSFCAT": ("cat", "Felis_catus", None),
          "ENSMFAT": ("crab-eating macaque", "Macaca_fascicularis", None), "ENSOART": ("sheep", "Ovis_aries_rambouillet", None),
          "ENSBTAT": ("cow", "Bos_taurus", None), "ENSOCUT": ("rabbit", "Oryctolagus_cuniculus", None),
          "ENSMUST": ("mouse", "Mus_musculus", "mm10__m6A"), "ENSRNOT": ("rat", "Rattus_norvegicus", "rn6__m6A"),
          "ENSSSCT": ("pig", "Sus_scrofa", "susScr11__m6A")}
SEEN = {"cow", "rabbit", "mouse", "rat", "pig"}       # in the model's 27 species
HALF, NEG_PER_POS, SEED = 100, 5, 0


def read_fasta_gz(path, keep):
    """{transcript id without version: sequence (RNA letters)} for the ids in `keep`"""
    out, cur, buf = {}, None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur is not None:
                    out[cur] = "".join(buf)
                tid = line[1:].split()[0].split(".")[0]
                cur, buf = (tid if tid in keep else None), []
            elif cur is not None:
                buf.append(line.strip())
        if cur is not None:
            out[cur] = "".join(buf)
    return {k: v.upper().replace("T", "U") for k, v in out.items()}


def window(seq, pos):
    lo, hi = pos - HALF, pos + HALF + 1
    w = seq[max(lo, 0):min(hi, len(seq))]
    return "N" * max(0, -lo) + w + "N" * max(0, hi - len(seq))


def build(tables, cdna, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows, report = [], []
    for f in sorted(Path(tables).glob("Table S*.xlsx")):
        n = int(re.findall(r"\d+", f.stem)[0])
        if not 5 <= n <= 25:
            continue
        sheets = pd.read_excel(f, sheet_name=None)
        t = pd.concat([s.assign(tissue=k) for k, s in sheets.items() if "transcript" in s.columns], ignore_index=True)
        pre = t.transcript.astype(str).str[:7].value_counts().index[0]
        if pre not in PREFIX:
            continue
        name, ens, own = PREFIX[pre]
        t["tid"] = t.transcript.astype(str).str.split(".").str[0]
        # the tables write the 5-mer in DNA letters and the sequences here are RNA: compare like with like. The
        # first build compared GGACT against GGACU and kept only the 5-mers with no T -- about 30 % of sites.
        t["kmer"] = t.kmer.astype(str).str.upper().str.replace("T", "U")
        t["site"] = t.transcript_site.astype(int)
        pos = (t.groupby(["tid", "site"])
                .agg(kmer=("kmer", "first"), mod_ratio=("mod_ratio", "max"), n_tissues=("tissue", "nunique"))
                .reset_index())
        # Every release directory given is tried and the one whose transcripts reproduce the atlas's own 5-mers
        # most often is kept: that is the release the atlas was aligned to, or the closest one available.
        best = None
        for cdir in str(cdna).split(","):
            for fa in Path(cdir).glob(f"{ens}.*.cdna.all.fa.gz"):
                try:
                    sq = read_fasta_gz(fa, set(pos.tid))
                except (EOFError, OSError) as e:
                    print(f"{name}: {fa} is incomplete ({type(e).__name__}), skipped"); continue
                okk = np.array([tid in sq and sq[tid][s_ - 2:s_ + 3] == k for tid, s_, k in zip(pos.tid, pos.site, pos.kmer)])
                if best is None or okk.mean() > best[2].mean():
                    best = (fa, sq, okk)
        if best is None:
            print(f"{name}: no usable cDNA file, skipped"); continue
        fa, seqs, okk = best
        pos["found"] = pos.tid.isin(seqs)
        pos["kmer_ok"] = okk
        good = pos[pos.kmer_ok]
        report.append(dict(species=name, table=f.stem, cdna=str(fa), sites=len(pos), transcript_found=pos.found.mean(),
                           kmer_match=pos.kmer_ok.mean(), kept=len(good)))
        called = set(zip(good.tid, good.site))
        # negatives: same transcripts, same 5-mer, not called anywhere
        cand = {}
        for tid in good.tid.unique():
            s = seqs[tid]
            for m in re.finditer(r"(?=(..A..))", s):
                p = m.start() + 2
                if (tid, p) not in called:
                    cand.setdefault(m.group(1), []).append((tid, p))
        negs = []
        for k, g in good.groupby("kmer"):
            pool = cand.get(k, [])
            take = min(len(pool), NEG_PER_POS * len(g))
            for i in rng.choice(len(pool), size=take, replace=False) if take else []:
                negs.append((pool[i][0], pool[i][1], k))
        for r in good.itertuples():
            rows.append(dict(species=name, seen=name in SEEN, own_pair=own, tid=r.tid, site=r.site, kmer=r.kmer,
                             label=1, mod_ratio=r.mod_ratio, seq=window(seqs[r.tid], r.site), cdna=str(fa)))
        for tid, p, k in negs:
            rows.append(dict(species=name, seen=name in SEEN, own_pair=own, tid=tid, site=p, kmer=k,
                             label=0, mod_ratio=np.nan, seq=window(seqs[tid], p), cdna=str(fa)))
        print(f"{name:20s} {f.stem} [{Path(fa).parent.name}]: {len(pos):,} sites, transcript found {pos.found.mean():.1%}, "
              f"5-mer matches {pos.kmer_ok.mean():.1%}, {len(good):,} positives, {len(negs):,} negatives")
    d = pd.DataFrame(rows)
    d["id"] = np.arange(len(d)).astype(str)
    d.drop(columns=["seq"]).to_parquet(out / "sites.parquet", index=False)
    pd.DataFrame(report).to_csv(out / "build_report.csv", index=False)
    pd.DataFrame(dict(id=d.id, dataset="hg38__m6A", seq=d.seq)).to_parquet(out / "zs_to_score.parquet", index=False)
    o = d[d.own_pair.notna()]
    pd.DataFrame(dict(id=o.id, dataset=o.own_pair, seq=o.seq)).to_parquet(out / "own_to_score.parquet", index=False)
    print(f"wrote {len(d):,} windows ({int(d.label.sum()):,} positives) over {d.species.nunique()} species")


if __name__ == "__main__" and sys.argv[1] == "build":
    build(sys.argv[2], sys.argv[3], sys.argv[4])


def analyse(out):
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = Path(out)
    d = pd.read_parquet(out / "sites.parquet")
    zs = pd.read_parquet(out / "zs_to_score_scored_globmod.parquet").set_index("id").logit
    d["zs"] = d.id.map(zs)
    own_f = out / "own_to_score_scored.parquet"
    if own_f.exists():
        d["own"] = d.id.map(pd.read_parquet(own_f).set_index("id").logit)
    rows = []
    for sp, g in d.groupby("species"):
        r = dict(species=sp, seen=bool(g.seen.iloc[0]), positives=int(g.label.sum()), negatives=int((g.label == 0).sum()),
                 auroc_zero_shot=roc_auc_score(g.label, g.zs), auprc_zero_shot=average_precision_score(g.label, g.zs),
                 chance_auprc=g.label.mean())
        if "own" in g and g.own.notna().all():
            r["auroc_own_head"] = roc_auc_score(g.label, g.own)
        p = g[g.label == 1]
        r["rho_modratio"] = spearmanr(p.zs, p.mod_ratio).statistic
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["seen", "auroc_zero_shot"], ascending=[True, False])
    t.to_csv(out / "per_species.csv", index=False)
    print(t.round(3).to_string(index=False))
    for seen, g in t.groupby("seen"):
        print(f"  {'seen' if seen else 'UNSEEN'} species: median AUROC {g.auroc_zero_shot.median():.3f} "
              f"(range {g.auroc_zero_shot.min():.3f}-{g.auroc_zero_shot.max():.3f}), n = {len(g)}")


if __name__ == "__main__" and sys.argv[1] == "analyse":
    analyse(sys.argv[2])


def exon_layout(gtf, keep):
    """{transcript: sorted junction positions in transcript coordinates, and the transcript length} from a GTF"""
    ex = {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "exon":
                continue
            m = re.search(r'transcript_id "([^"]+)"', f[8]); n = re.search(r'exon_number "(\d+)"', f[8])
            if not m or m.group(1) not in keep:
                continue
            ex.setdefault(m.group(1), []).append((int(n.group(1)), int(f[4]) - int(f[3]) + 1))
    out = {}
    for tid, e in ex.items():
        lens = [l for _, l in sorted(e)]
        out[tid] = (np.cumsum(lens)[:-1], int(sum(lens)))
    return out


def junctions(out, gtf_dir):
    """distance of every site to its transcript's nearest exon junction and nearest end. A site at >= 100 nt from
    both has a transcript window identical to its genomic window -- the window the model was trained on."""
    from sklearn.metrics import roc_auc_score
    out = Path(out)
    d = pd.read_parquet(out / "sites.parquet")
    d["zs"] = d.id.map(pd.read_parquet(out / "zs_to_score_scored_globmod.parquet").set_index("id").logit)
    name_of = {v[0]: v[1] for v in PREFIX.values()}
    parts = []
    for sp, g in d.groupby("species"):
        # the GTF must come from the same release as the cDNA the sites were read from: first the cDNA's own
        # directory (a release directory holds both), else `gtf_dir`, which holds the current release's GTFs
        cdir = Path(g.cdna.iloc[0]).parent
        gtf = next(cdir.glob(f"{name_of[sp]}.*.gtf.gz"), None) or next(Path(gtf_dir).glob(f"{name_of[sp]}.*.gtf.gz"), None)
        if gtf is None:
            continue
        try:
            lay = exon_layout(gtf, set(g.tid))
        except (EOFError, OSError):
            print(f"{sp}: {gtf.name} incomplete, skipped"); continue
        jd, ed, ok = [], [], []
        for tid, s in zip(g.tid, g.site):
            if tid not in lay:
                jd.append(np.nan); ed.append(np.nan); continue
            j, L = lay[tid]
            jd.append(float(np.min(np.abs(j - s))) if len(j) else np.inf)
            ed.append(float(min(s, L - 1 - s)))
        g = g.assign(dist_jx=jd, dist_end=ed)
        parts.append(g)
    d = pd.concat(parts)
    d.to_parquet(out / "sites_junctions.parquet", index=False)
    rows = []
    for sp, g in d.groupby("species"):
        g = g.dropna(subset=["dist_jx"])
        far = g[(g.dist_jx >= 100) & (g.dist_end >= 100)]
        near = g[g.dist_jx < 100]
        rows.append(dict(species=sp, mapped=len(g),
                         genomic_equivalent=len(far), pos_far=int(far.label.sum()),
                         auroc_far=roc_auc_score(far.label, far.zs) if far.label.nunique() == 2 else np.nan,
                         auroc_near_jx=roc_auc_score(near.label, near.zs) if near.label.nunique() == 2 else np.nan,
                         pos_rate_far=far.label.mean(), pos_rate_near=near.label.mean()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "junctions":
    junctions(sys.argv[2], sys.argv[3])


def strat_auc(g, score, key="kmer"):
    """AUROC inside each 5-mer, weighted by its positives: a scorer that reads only the 5-mer gets exactly 0.5"""
    from sklearn.metrics import roc_auc_score
    num = den = 0.0
    for _, s in g.groupby(key):
        if s.label.nunique() == 2:
            num += roc_auc_score(s.label, s[score]) * s.label.sum()
            den += s.label.sum()
    return num / den if den else np.nan


def report(out, nboot=300):
    """the headline table: genomic-equivalent sites only, 5-mer-stratified AUROC with a bootstrap interval, the
    zero-shot head for every species and the species' own head where it has an m6A pair"""
    out = Path(out)
    d = pd.read_parquet(out / "sites_junctions.parquet")
    own_f = out / "own_to_score_scored.parquet"
    if own_f.exists():
        d["own"] = d.id.map(pd.read_parquet(own_f).set_index("id").logit)
    rng = np.random.default_rng(SEED)
    rows = []
    for sp, g in d.groupby("species"):
        g = g.dropna(subset=["dist_jx"])
        far = g[(g.dist_jx >= 100) & (g.dist_end >= 100)]
        near = g[(g.dist_jx < 100) & (g.dist_end >= 100)]
        if far.label.sum() < 50:
            continue
        r = dict(species=sp, seen=bool(g.seen.iloc[0]), own_pair=g.own_pair.iloc[0],
                 positives_far=int(far.label.sum()), negatives_far=int((far.label == 0).sum()),
                 called_rate_far=far.label.mean(), called_rate_near_jx=near.label.mean(),
                 auroc_zero_shot=strat_auc(far, "zs"))
        bs = []
        P, N = far[far.label == 1], far[far.label == 0]
        for _ in range(nboot):
            b = pd.concat([P.iloc[rng.integers(0, len(P), len(P))], N.iloc[rng.integers(0, len(N), len(N))]])
            bs.append(strat_auc(b, "zs"))
        r["ci_lo"], r["ci_hi"] = np.percentile(bs, [2.5, 97.5])
        if "own" in far and far.own.notna().all():
            r["auroc_own_head"] = strat_auc(far, "own")
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["seen", "auroc_zero_shot"], ascending=[True, False])
    t.to_csv(out / "per_species_far.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "report":
    report(sys.argv[2])


# ---- genomic windows: the window the model was trained on, for every site ----------------------------------------
# The transcript windows above are spliced within 100 nt of an exon junction, which the model never saw in training
# (its windows are genomic), and the first analysis therefore had to restrict itself to sites far from junctions --
# a restriction chosen after the pooled result was seen. This maps every site through its transcript's exons onto
# the genome and cuts the genomic window instead, so no site has to be set aside.

# Genomes are the NCBI GenBank (GCA) copies of the assemblies Ensembl annotates -- Ensembl's FTP serves ~0.1 MB/s per
# connection, NCBI ~10 MB/s. Sequence names are translated to Ensembl's with the assembly report: an assembled
# molecule by its Assigned-Molecule (1, X, A1, MT), anything else by its GenBank accession, with and without version.
# The per-site check below (centre A, genomic 5-mer = transcript 5-mer) catches any wrong translation.
GENOMES = {  # species: (genome file glob in ncbi_genomes, GTF directory)
    "dog": ("GCA_014441545.1_ROS_Cfam_1.0_genomic.fna.gz", "ensembl_gtf_current"),
    "crab-eating macaque": ("GCA_011100615.1_Macaca_fascicularis_6.0_genomic.fna.gz", "ensembl_gtf_current"),
    "rabbit": ("GCA_000003625.1_OryCun2.0_genomic.fna.gz", "ensembl_gtf_current"),
    "pig": ("GCA_000003025.6_Sscrofa11.1_genomic.fna.gz", "ensembl_gtf_current"),
    "mouse": ("GCA_000001635.9_GRCm39_genomic.fna.gz", "ensembl_gtf_current"),
    "rat": ("GCA_036323735.1_GRCr8_genomic.fna.gz", "ensembl_gtf_current"),
    "cow": ("GCA_002263795.4_ARS-UCD2.0_genomic.fna.gz", "ensembl_gtf_current"),
    "cat": ("GCA_000181335.4_Felis_catus_9.0_genomic.fna.gz", "ensembl_r110"),
    "sheep": ("GCA_002742125.1_Oar_rambouillet_v1.0_genomic.fna.gz", "ensembl_r110"),
}
COMP = str.maketrans("ACGTN", "TGCAN")


def exon_coords(gtf, keep):
    """{transcript: (chrom, strand, [(start, end), ...] in TRANSCRIPT order)} from a GTF, 1-based inclusive"""
    ex = {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "exon":
                continue
            m = re.search(r'transcript_id "([^"]+)"', f[8])
            if not m or m.group(1) not in keep:
                continue
            n = int(re.search(r'exon_number "(\d+)"', f[8]).group(1))
            ex.setdefault(m.group(1), [f[0], f[6], []])[2].append((n, int(f[3]), int(f[4])))
    return {t: (c, s, [(a, b) for _, a, b in sorted(e)]) for t, (c, s, e) in ex.items()}


def tx_to_genome(layout, p):
    """0-based transcript position -> 1-based genome position, or None past the annotated exons"""
    c, s, exons = layout
    for a, b in exons:
        n = b - a + 1
        if p < n:
            return c, s, (a + p if s == "+" else b - p)
        p -= n
    return None


def ensembl_names(report):
    """GenBank accession -> the name Ensembl's GTF uses for it"""
    out = {}
    for line in open(report):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 5 or f[4] == "na":
            continue
        # Ensembl names a chromosome by the Assigned-Molecule column (1, X, A1, MT); Sequence-Name varies by
        # submitter (Chr1, chr1, Chromosome1, chrA1) and is tried second
        out[f[4]] = [f[2], f[0]] if f[1] == "assembled-molecule" else [f[4], f[4].split(".")[0]]
    return out


def read_genome(path, chroms):
    rpt = Path(str(path).replace("_genomic.fna.gz", "_assembly_report.txt"))
    names = ensembl_names(rpt) if rpt.exists() else {}
    out, name, buf = {}, None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    out[name] = "".join(buf)
                nm = line[1:].split()[0]
                nm = next((a for a in names.get(nm, [nm]) if a in chroms), None)
                name, buf = nm, []
            elif name is not None:
                buf.append(line.strip().upper())
        if name is not None:
            out[name] = "".join(buf)
    return out


def genomic(out, ext):
    out, ext = Path(out), Path(ext)
    d = pd.read_parquet(out / "sites.parquet")
    tx_seq = pd.read_parquet(out / "zs_to_score.parquet").set_index("id").seq
    rows, rep = [], []
    for sp, g in d.groupby("species"):
        if sp not in GENOMES:
            continue
        gpat, gdir = GENOMES[sp]
        fa = next((ext / "ncbi_genomes").glob(gpat), None)
        cdir = Path(g.cdna.iloc[0]).parent
        gtf = next(cdir.glob(f"{PREFIX_NAME[sp]}.*.gtf.gz"), None) or next((ext / gdir).glob(f"{PREFIX_NAME[sp]}.*.gtf.gz"), None)
        if fa is None or gtf is None:
            print(f"{sp}: genome or GTF missing, skipped"); continue
        lay = exon_coords(gtf, set(g.tid))
        mapped = [tx_to_genome(lay[t], s) if t in lay else None for t, s in zip(g.tid, g.site)]
        chroms = {m[0] for m in mapped if m}
        G = read_genome(fa, chroms)
        ok_c = ok_k = n = 0
        for (r_id, t, s, k), m in zip(zip(g.id, g.tid, g.site, g.kmer), mapped):
            if m is None or m[0] not in G:
                continue
            c, st, pos1 = m
            seq = G[c]
            p0 = pos1 - 1
            # 1001 nt, as stored in prep_h: the model crops its own 201-nt window, and gc_1001 of HiRM-ST needs
            # the full width
            lo, hi = p0 - 500, p0 + 501
            w = "N" * max(0, -lo) + seq[max(lo, 0):min(hi, len(seq))] + "N" * max(0, hi - len(seq))
            if st == "-":
                w = w.translate(COMP)[::-1]
            w = w.upper().replace("T", "U")
            n += 1
            ok_c += w[500] == "A"
            ok_k += w[498:503] == k
            if w[500] == "A":
                rows.append(dict(id=r_id, seq=w, chrom=c, strand=st, gpos=pos1, kmer_genomic=w[498:503]))
        rep.append(dict(species=sp, sites=len(g), mapped=n, centre_is_A=ok_c / max(n, 1), genomic_5mer_equals_tx=ok_k / max(n, 1)))
        print(f"{sp:20s} {len(g):,} sites, mapped {n:,}, centre A {ok_c / max(n,1):.1%}, "
              f"genomic 5-mer = transcript 5-mer {ok_k / max(n,1):.1%}")
        del G
    w = pd.DataFrame(rows)
    w.to_parquet(out / "genomic_windows.parquet", index=False)
    pd.DataFrame(rep).to_csv(out / "genomic_report.csv", index=False)
    pd.DataFrame(dict(id=w.id, dataset="hg38__m6A", seq=w.seq)).to_parquet(out / "zsg_to_score.parquet", index=False)
    own = d.set_index("id").own_pair
    o = w[w.id.map(own).notna()]
    pd.DataFrame(dict(id=o.id, dataset=o.id.map(own), seq=o.seq)).to_parquet(out / "owng_to_score.parquet", index=False)
    print(f"wrote {len(w):,} genomic windows")


PREFIX_NAME = {v[0]: v[1] for v in PREFIX.values()}

if __name__ == "__main__" and sys.argv[1] == "genomic":
    genomic(sys.argv[2], sys.argv[3])


# ---- report on genomic windows: every site, both models ----------------------------------------------------------
def strat_ap(g, score, key="kmer", ratio=5.0):
    """AUPRC inside each 5-mer, negatives reweighted to `ratio` per positive (chance 1/(1+ratio)), weighted by
    positives -- figure 6's prevalence adjustment applied per stratum"""
    from sklearn.metrics import average_precision_score
    num = den = 0.0
    for _, s in g.groupby(key):
        npos = int(s.label.sum()); nneg = len(s) - npos
        if npos and nneg:
            w = np.where(s.label.values == 1, 1.0, ratio * npos / nneg)
            num += average_precision_score(s.label, s[score], sample_weight=w) * npos
            den += npos
    return num / den if den else np.nan


def greport(out, nboot=300):
    """5-mer-stratified AUROC/AUPRC on GENOMIC windows for all sites (no junction restriction), with near/far
    strata reported beside it, a bootstrap CI, and the best single composition feature chosen per species on the
    test data itself (a generous baseline)."""
    out = Path(out)
    d = pd.read_parquet(out / "sites_junctions.parquet")
    w = pd.read_parquet(out / "genomic_windows.parquet").set_index("id")
    d = d[d.id.isin(w.index)].copy()
    d["seq"] = d.id.map(w.seq).str[400:601]             # the central 201 nt the model reads
    d["kmer"] = d.id.map(w.kmer_genomic)                # stratify on the genomic 5-mer actually scored
    cols = {}
    for name, f in [("S_zs", "zsg_to_score_scored_globmod.parquet"), ("S_own", "owng_to_score_scored.parquet"),
                    ("ST_zs", "zsg_to_score_scored_globmod_annot.parquet"), ("ST_own", "owng_to_score_scored_annot.parquet")]:
        if (out / f).exists():
            d[name] = d.id.map(pd.read_parquet(out / f).set_index("id").logit)
            cols[name] = True
    feats = {}
    for h in (10, 25, 50, 100):
        sub = d.seq.str[100 - h:100 + h + 1]
        for b in "ACGU":
            feats[f"{b}_{h}"] = sub.str.count(b) / (2 * h + 1)
        feats[f"GC_{h}"] = feats[f"G_{h}"] + feats[f"C_{h}"]
    F = pd.DataFrame(feats, index=d.index)
    rng = np.random.default_rng(SEED)
    rows = []
    for sp, g in d.groupby("species"):
        g = g.dropna(subset=["dist_jx"])
        strata = {"all": g, "far": g[(g.dist_jx >= 100) & (g.dist_end >= 100)], "near_jx": g[g.dist_jx < 100]}
        for st, s in strata.items():
            if s.label.sum() < 50:
                continue
            r = dict(species=sp, seen=bool(g.seen.iloc[0]), stratum=st, positives=int(s.label.sum()),
                     negatives=int((s.label == 0).sum()), called_rate=s.label.mean())
            for c in cols:
                if s[c].notna().all():
                    r[f"auroc_{c}"] = strat_auc(s, c)
                    r[f"auprc_{c}"] = strat_ap(s, c)
            comp, cname = max((strat_auc(s.assign(x=sg * F.loc[s.index, c]), "x"), ("-" if sg < 0 else "+") + c)
                              for c in F.columns for sg in (1, -1))
            r["auroc_comp"], r["comp_feature"] = comp, cname
            sg = -1 if cname[0] == "-" else 1
            r["auprc_comp"] = strat_ap(s.assign(x=sg * F.loc[s.index, cname[1:]]), "x")
            if st == "all":
                P, N = s[s.label == 1], s[s.label == 0]
                for c in ("S_zs", "ST_zs"):
                    if c in cols:
                        bs = [strat_auc(pd.concat([P.iloc[rng.integers(0, len(P), len(P))],
                                                   N.iloc[rng.integers(0, len(N), len(N))]]), c) for _ in range(nboot)]
                        r[f"ci_lo_{c}"], r[f"ci_hi_{c}"] = np.percentile(bs, [2.5, 97.5])
                        r[f"beats_comp_{c}"] = r[f"ci_lo_{c}"] > comp
            rows.append(r)
    t = pd.DataFrame(rows).sort_values(["stratum", "seen", "species"])
    t.to_csv(out / "genomic_per_species.csv", index=False)
    show = [c for c in t.columns if c.startswith(("auroc", "beats")) or c in ("species", "seen", "stratum", "positives", "comp_feature")]
    with pd.option_context("display.width", 250):
        print(t[show].round(3).to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "greport":
    greport(sys.argv[2])


def trained_baseline(out, folds=5):
    """The strongest baseline we can give the comparison: a logistic regression TRAINED ON THE ATLAS LABELS of each
    species (5-fold CV, out-of-fold scores), on the same 41 annotation features HiRM-ST receives, on the base
    composition features, and on both. The zero-shot model has never seen these labels; the baseline has."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = Path(out)
    d = pd.read_parquet(out / "sites_junctions.parquet")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t_ = pq.read_table(out / "genomic_windows.parquet", columns=["id", "seq", "kmer_genomic"])
    t_ = t_.set_column(1, "seq", pc.utf8_slice_codeunits(t_["seq"], 400, 601))   # the 201 nt the model reads
    w = t_.to_pandas().set_index("id")
    del t_
    q = pd.read_parquet(out / "zsg_to_score.parquet", columns=["id"])
    A = pd.DataFrame(np.load(out / "zsg_annot_feats.npy"), index=q.id.values).add_prefix("a")
    d = d[d.id.isin(w.index)].dropna(subset=["dist_jx"]).copy()
    d["kmer"] = d.id.map(w.kmer_genomic)
    seq = d.id.map(w.seq)
    comp = {}
    for h in (10, 25, 50, 100):
        sub = seq.str[100 - h:100 + h + 1]
        for b in "ACGU":
            comp[f"{b}_{h}"] = (sub.str.count(b) / (2 * h + 1)).values
    C = pd.DataFrame(comp, index=d.index)
    An = A.loc[d.id.values].set_index(d.index)
    for n, f in [("S", "zsg_to_score_scored_globmod.parquet"), ("ST", "zsg_to_score_scored_globmod_annot.parquet")]:
        d[n] = d.id.map(pd.read_parquet(out / f).set_index("id").logit)
    rows = []
    for sp, g in d.groupby("species"):
        for st, s in {"all": g, "far": g[(g.dist_jx >= 100) & (g.dist_end >= 100)]}.items():
            r = dict(species=sp, seen=bool(g.seen.iloc[0]), stratum=st, positives=int(s.label.sum()),
                     S=strat_auc(s, "S"), ST=strat_auc(s, "ST"))
            for name, X in [("lr_annot", An.loc[s.index]), ("lr_comp", C.loc[s.index]),
                            ("lr_annot_comp", pd.concat([An.loc[s.index], C.loc[s.index]], axis=1))]:
                oof = np.zeros(len(s))
                for tr, te in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, s.label):
                    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
                    m.fit(X.values[tr], s.label.values[tr])
                    oof[te] = m.decision_function(X.values[te])
                r[name] = strat_auc(s.assign(x=oof), "x")
            rows.append(r)
            print(r, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "genomic_trained_baseline.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "trained_baseline":
    trained_baseline(sys.argv[2])
