"""Converts result files written by the original scripts into the names used in this repository.

The experiments were run with an earlier version of these scripts, whose JSON keys and file names were in French.
The code here is a translation: tests check that it gives the same numbers on the saved probabilities. This tool is
the only place where the old names are kept. It renames keys and files; it never changes a value.

  python import_results.py meta    OLD/meta.json             -> results/meta_public.json
  python import_results.py v1      OLD_DIR                   -> results/v1_leaky/   (<model>_g<seed>.json, .npy)
  python import_results.py runs    OLD_DIR                   -> results/cv/         (cv_*, finalistes.json)
                                                                results/hud_mask/   (masque_*)
                                                                results/hard_negatives/ (dur_*)
                                                                results/final_runs/ (final*_*.json; weights ignored)
  python import_results.py holdout OLD_DIR OLD/meta_p10.json -> results/holdout/    (test_p10.json, proba_*.npy)
"""
import argparse
import json
import re
import shutil
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
KEYS = {
    "partie": "game", "modele": "model", "graine": "seed", "graines": "seeds", "travail": "job", "sonde": "probe",
    "rappel": "recall", "exactitude_equilibree": "balanced_accuracy", "exactitude_ponderee_2025": "accuracy_2025_weights",
    "ic95_exactitude_equilibree": "ci95_balanced_accuracy", "ic95_exactitude_ponderee_2025": "ci95_accuracy_2025_weights",
    "ic95_macro_f1": "ci95_macro_f1", "ic95_accuracy": "ci95_accuracy", "ic95_dans_la_partie": "ci95_within_game",
    "ic95_accuracy_rep0": "ci95_accuracy_rep0", "rappel_rep0": "recall_rep0",
    "par_pli": "per_fold", "par_partie": "per_game", "principal": "main", "serie": "series",
    "auc_lancer": "cast_auc", "n_lancers": "n_casts", "temps_s": "time_s", "pas_sautes": "skipped_steps",
    "latence_ms": "latency_ms", "resultats": "results", "fuite": "leak", "plis": "folds", "pli": "fold",
    "erreurs": "errors", "epoques_tete": "epochs_head", "epoques_ft": "epochs_ft", "duree_s": "duration_s",
    "test_avec_jumelle_en_train": "test_with_twin_in_train", "ecart_median_s_au_train": "median_gap_s_to_train",
    "n_rafales": "n_bursts", "gap_rafale_s": "burst_gap_s", "classes_par_bloc": "classes_per_block",
    "accuracy_moy": "accuracy_mean", "accuracy_et": "accuracy_std", "macro_f1_moy": "macro_f1_mean",
    "confusion_cumulee": "confusion_sum",
    "aleatoire": "random", "rafales": "bursts", "blocs": "blocks",
    "notebook/aleatoire": "notebook/random", "notebook/rafales": "notebook/bursts", "notebook/blocs": "notebook/blocks",
    "correcte/split_notebook": "standard/split_notebook", "correcte/aleatoire": "standard/random",
    "correcte/rafales": "standard/bursts", "correcte/blocs": "standard/blocks",
    "blocs_acc": "blocks_acc", "blocs_f1": "blocks_f1", "blocs_ic95": "blocks_ci95", "blocs_rappel": "blocks_recall",
    "blocs_confusion": "blocks_confusion", "blocs_rappel_miss": "blocks_recall_miss",
    "rafales_acc": "bursts_acc", "rafales_f1": "bursts_f1", "rafales_rappel_miss": "bursts_recall_miss",
    "rappel_HIT_touche_champion": "hit_recall_champion", "rappel_HIT_touche_sbire_monstre": "hit_recall_minion_monster",
    "rappel_touche_champion": "recall_hit_champion", "rappel_touche_sbire_monstre": "recall_hit_minion_monster",
}
KEYS |= {"avant": "before_cast", "idle_cle": "idle_keyframe", "part_idle": "idle_share", "top3_graine0": "top3_seed0", "ordre_3_graines": "order_3_seeds"}
VALUES = {"avant": "before_cast", "idle_cle": "idle_keyframe", "touche_champion": "hit_champion", "touche_sbire_monstre": "hit_minion_monster", "rate": "miss",
          "pas_de_lancer": "no_cast", "ambigu": "ambiguous"}
FOLDERS = {"cv_": "cv", "masque_": "hud_mask", "dur_": "hard_negatives", "final_": "final_runs", "finaldur_": "final_runs"}


def target(name):
    """(folder, new name). The prefix is dropped where the folder says it already."""
    prefix = name.split("_")[0] + "_"
    keep = {"final_": "final_", "finaldur_": "finalhard_"}.get(prefix, "")
    return FOLDERS[prefix], keep + name[len(prefix):]


def convert(o):
    if isinstance(o, dict):
        return {KEYS.get(k, VALUES.get(k, k)).replace("finaldur_", "finalhard_"): convert(v) for k, v in o.items()}
    if isinstance(o, list):
        return [convert(v) for v in o]
    if isinstance(o, str):              # values too: verdicts, roles (serie_0.4), job names (masque_..., dur_...)
        o = VALUES.get(o, o)
        return "series_" + o[6:] if o.startswith("serie_") else re.sub("^(final)?dur_", r"\1hard_", o.replace("masque_", "hudmask_"))
    return o


def convert_json(src, dst, indent=1):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(convert(json.loads(Path(src).read_text(encoding="utf-8"))), indent=indent, ensure_ascii=False),
                   encoding="utf-8")


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["meta", "v1", "runs", "holdout"])
    ap.add_argument("source", type=Path)
    ap.add_argument("meta", type=Path, nargs="?")
    a = ap.parse_args()
    if a.what == "meta":
        convert_json(a.source, RESULTS / "meta_public.json", indent=None)
    elif a.what == "v1":
        for f in sorted(a.source.glob("*_g*.json")):
            convert_json(f, RESULTS / "v1_leaky" / f.name)
        for f in sorted(a.source.glob("*_g*_proba_*.npy")):
            copy(f, RESULTS / "v1_leaky" / f.name.replace("_proba_sonde", "_proba_probe"))
    elif a.what == "runs":
        for f in sorted(a.source.glob("*_g*.json")):
            folder, name = target(f.name)
            convert_json(f, RESULTS / folder / name)
        for f in sorted(a.source.glob("*_g*_proba*.npy")):
            folder, name = target(f.name)
            name = name.replace("_proba_sonde.npy", "_proba_probe.npy").replace("_proba.npy", "_proba_finetune.npy")
            copy(f, RESULTS / folder / name)
        if (a.source / "finalistes.json").exists():
            convert_json(a.source / "finalistes.json", RESULTS / "cv" / "finalists.json")
    else:
        if a.meta is None:
            ap.error("holdout needs the path of the old meta_p10.json too")
        convert_json(a.source / "test_p10.json", RESULTS / "holdout" / "holdout.json")
        convert_json(a.meta, RESULTS / "holdout" / "meta_public.json", indent=None)
        for f in sorted(a.source.glob("proba_*.npy")):
            copy(f, RESULTS / "holdout" / f.name.replace("_finaldur_", "_finalhard_"))


if __name__ == "__main__":
    main()
