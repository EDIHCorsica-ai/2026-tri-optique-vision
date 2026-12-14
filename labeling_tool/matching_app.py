"""Outil de correspondance Haut (Top) / Bas (Bottom) entre châtaignes.

Un saut d'extraction est invisible dans `sample_num` : l'appariement est donc
un alignement de séquences (Needleman-Wunsch) scoré sur Vide/non-Vide et sur
la **taille** de la châtaigne. Voir `chataigne_matching.py` pour le détail.

Trois modes (barre latérale) :

- **Aligner** : relance l'alignement sur tout le dataset et affiche le résumé.
- **Vérifier** : parcourt les châtaignes douteuses (`low_confidence`,
  `missing_pair`, `secondary_mismatch`) pour correction manuelle.
- **Galerie** : grille paginée pour une revue visuelle rapide.

Lancement :
    streamlit run labeling_tool/matching_app.py
"""

import os

import pandas as pd
import streamlit as st
from PIL import Image

import chataigne_matching as cm

st.set_page_config(page_title="Correspondance Haut/Bas — Châtaignes", layout="wide")

LABELS = ["Conforme", "NON Conforme", "PIETRA", "Vide"]


@st.cache_data(show_spinner=False)
def cached_samples_index():
    return cm.load_samples_index()


@st.cache_data(show_spinner=False)
def cached_tags_lookup():
    return cm.load_tags_lookup()


@st.cache_data(show_spinner=False)
def cached_area_lookup():
    return cm.load_area_lookup()


@st.cache_data(show_spinner=False)
def load_thumbnail(filename, max_size=260):
    img = Image.open(os.path.join(cm.IMAGES_DIR, filename))
    img.thumbnail((max_size, max_size))
    return img


def summarize(matching_df):
    rows = []
    for (run_id, cam_num), g in matching_df.groupby(["run_id", "cam_num"]):
        by_id = g.groupby("chataigne_id").first()
        n = len(by_id)
        missing = int(by_id["missing_pair"].sum())
        paired = by_id[~by_id["missing_pair"]]
        rows.append(
            {
                "run_id": run_id,
                "cam_num": cam_num,
                "chataignes": n,
                "appariées": n - missing,
                "missing_pair": missing,
                "low_confidence": int(paired["low_confidence"].sum()),
                "secondary_mismatch": int(paired["secondary_mismatch"].sum()),
                "taux": f"{(n - missing) / n:.0%}" if n else "-",
            }
        )
    return pd.DataFrame(rows)


def status_of(row):
    if bool(row["missing_pair"]):
        return "🚩 missing_pair"
    if bool(row["low_confidence"]):
        return "⚠️ low_confidence"
    if bool(row["secondary_mismatch"]):
        return "🏷️ secondary_mismatch"
    return "✅"


def mode_align():
    st.title("Alignement Haut / Bas")
    st.caption(
        "Alignement de séquences (Needleman-Wunsch) : un saut d'extraction est invisible dans "
        "sample_num, donc l'appariement se fait sur l'ordre + la taille de la châtaigne, avec "
        "des sauts explicites de chaque côté. Les tags chunk/multiple sont volontairement exclus "
        "du score et servent de validation indépendante."
    )

    areas = cached_area_lookup()
    if not areas:
        st.error(
            "Descripteurs de taille absents. Lance d'abord :\n\n"
            "`python labeling_tool/extract_features.py`\n\n"
            "(quelques minutes, une seule fois). Sans eux l'alignement n'utiliserait que le "
            "label binaire Vide/non-Vide, nettement moins fiable."
        )
    else:
        st.caption(f"{len(areas)} descripteurs de taille en cache.")

    if st.button("🔄 Réaligner tout le dataset", type="primary", disabled=not areas):
        bar = st.progress(0.0, text="Alignement...")
        state = {"i": 0}
        total = 42

        def progress(run_id, cam):
            state["i"] += 1
            bar.progress(min(1.0, state["i"] / total), text=f"{run_id} canal {cam}")

        cm.align_and_save_all(cached_samples_index(), cached_tags_lookup(), areas, progress=progress)
        bar.empty()
        st.success("Alignement terminé.")
        st.rerun()

    matching_df = cm.load_matching_csv()
    if matching_df.empty:
        st.info("Aucun alignement enregistré — clique sur le bouton ci-dessus.")
        return

    s = summarize(matching_df)
    total, paired = s["chataignes"].sum(), s["appariées"].sum()
    sure = paired - s["low_confidence"].sum()
    st.write(
        f"**{total}** châtaignes · **{paired}** appariées ({paired / total:.1%}) · "
        f"**{sure}** sûres (confiance ≥ {cm.SURE_THRESHOLD:.2f}) · "
        f"**{s['missing_pair'].sum()}** sans contrepartie"
    )
    st.dataframe(s, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Exporter les paires sûres")
    st.caption(
        "Écrit `match.csv` à la racine : une paire par ligne, deux colonnes "
        "(`top_filename`, `bottom_filename`). Par défaut **toutes les paires alignées** "
        "sont exportées — la revue visuelle a montré que celles sous le seuil « sûre » "
        "restent majoritairement correctes. Monte le seuil pour être plus strict."
    )
    max_conf = cm.pair_confidence(0.0)
    thr = st.slider(
        "Seuil de confiance", 0.0, round(max_conf, 2), float(cm.EXPORT_THRESHOLD), 0.01,
        help=f"La confiance plafonne à {max_conf:.2f} (une paire parfaite reste incertaine "
             f"tant que ~{(1-cm.CONF_PRIOR)*100:.0f} % de l'alignement global peut être erroné).",
    )
    sure_mask = (
        (pd.to_numeric(matching_df["confidence"], errors="coerce") >= thr)
        & (~matching_df["missing_pair"])
        & (matching_df["cam_position"] == "T")
    )
    n_preview = int(sure_mask.sum())
    st.write(f"→ **{n_preview}** paires seraient exportées.")
    if st.button("💾 Écrire match.csv"):
        n, tot = cm.export_match_csv(threshold=thr)
        st.success(f"{n} paires écrites dans match.csv ({n/tot:.1%} des {tot} châtaignes).")


def mode_review(labeler):
    st.title("Vérifier les châtaignes douteuses")
    st.caption(
        "Paires signalées par l'alignement. Corrige le label, ou choisis manuellement "
        "le bon partenaire sur l'autre caméra."
    )

    matching_df = cm.load_matching_csv()
    if matching_df.empty:
        st.info("Aucun alignement enregistré — utilise le mode « Aligner ».")
        return

    run_ids = sorted(matching_df["run_id"].unique())
    run_sel = st.sidebar.multiselect("Run", run_ids, default=run_ids)
    df = matching_df[matching_df["run_id"].isin(run_sel)]

    choice = st.sidebar.radio(
        "Filtrer", ["Douteuses (taille)", "Sans contrepartie", "Tags incohérents", "Toutes signalées"], index=0
    )
    by_id = df.groupby("chataigne_id").first()
    paired = ~by_id["missing_pair"]
    if choice == "Douteuses (taille)":
        flagged = by_id[paired & by_id["low_confidence"]]
    elif choice == "Sans contrepartie":
        flagged = by_id[by_id["missing_pair"]]
    elif choice == "Tags incohérents":
        flagged = by_id[paired & by_id["secondary_mismatch"]]
    else:
        flagged = by_id[by_id["missing_pair"] | by_id["low_confidence"] | by_id["secondary_mismatch"]]
    flagged_ids = sorted(flagged.index.tolist())

    st.write(f"**{len(flagged_ids)}** châtaigne(s) sur ce filtre.")
    if not flagged_ids:
        st.success("Rien à signaler 🎉")
        return
    if not labeler:
        st.warning("Indique ton nom/pseudo dans la barre latérale pour pouvoir enregistrer une correction.")

    samples_index = cached_samples_index()
    tags_lookup = cached_tags_lookup()
    max_shown = st.sidebar.selectbox("Nombre affiché", [10, 25, 50], index=0)

    for cid in flagged_ids[:max_shown]:
        group = matching_df[matching_df["chataigne_id"] == cid].sort_values("cam_position")
        first = group.iloc[0]
        st.markdown("---")
        delta = first["size_delta"]
        extra = f" · écart de taille {delta}σ" if delta == delta and delta != "" else ""
        st.subheader(f"{cid}  {status_of(first)}{extra}")

        run_id = first["run_id"]
        cam_num = int(first["cam_num"])
        present = set(group["cam_position"])

        cols = st.columns(2)
        for pos, col in zip(["T", "B"], cols):
            with col:
                rows = group[group["cam_position"] == pos]
                if rows.empty:
                    st.warning(f"Aucune image {pos}")
                    continue
                row = rows.iloc[0]
                st.image(load_thumbnail(row["filename"]), use_container_width=True)
                st.markdown(f"**{pos} — {row['label']}** (sample_num {row['sample_num']})")
                st.caption(
                    f"{row['filename']} · surface={row['area']} · "
                    f"chunk={bool(row['chunk'])} · multiple={bool(row['multiple'])}"
                )
                current = row["label"] if row["label"] in LABELS else LABELS[0]
                new_label = st.selectbox(
                    "Corriger vers", LABELS, index=LABELS.index(current), key=f"fix_{row['filename']}"
                )
                if st.button("💾 Enregistrer le label", key=f"save_{row['filename']}", disabled=not labeler):
                    cm.update_label(row["filename"], new_label, labeler)
                    st.success(f"{row['filename']} → {new_label}")
                    st.rerun()

        missing_pos = "B" if "B" not in present else ("T" if "T" not in present else None)
        st.markdown("**Choisir manuellement le partenaire**")
        target_pos = missing_pos or st.radio(
            "Corriger le lien côté", ["B", "T"], horizontal=True, key=f"target_pos_{cid}"
        )
        own_pos = "T" if target_pos == "B" else "B"
        own_row = group[group["cam_position"] == own_pos]
        default_sample = int(own_row.iloc[0]["sample_num"]) if not own_row.empty else 0

        pick = st.columns([1, 2, 1])
        target_sample = pick[0].number_input(
            "sample_num cible", value=default_sample, step=1, key=f"target_sample_{cid}"
        )
        candidate = cm.nearest_image(samples_index, run_id, target_pos, cam_num, target_sample)
        with pick[1]:
            if candidate is None:
                st.warning(f"Aucune image {target_pos} pour ce canal.")
            else:
                st.image(load_thumbnail(candidate["filename"]), use_container_width=True)
                st.caption(
                    f"{candidate['filename']} — sample_num {candidate['sample_num']} — {candidate['label_principal']}"
                )
        with pick[2]:
            st.write("")
            st.write("")
            if st.button("🔗 Lier", key=f"link_{cid}", disabled=not labeler or candidate is None):
                cm.update_channel_partner(cid, candidate["filename"], samples_index, tags_lookup)
                st.success(f"{cid} lié à {candidate['filename']}")
                st.rerun()


def mode_gallery():
    st.title("Galerie des châtaignes")
    st.caption("Parcourt chaque paire Top/Bottom, canal par canal.")

    matching_df = cm.load_matching_csv()
    if matching_df.empty:
        st.info("Aucun alignement enregistré — utilise le mode « Aligner ».")
        return

    run_ids = sorted(matching_df["run_id"].unique())
    run_sel = st.sidebar.selectbox("Run", run_ids)
    df = matching_df[matching_df["run_id"] == run_sel]

    cams = sorted(df["cam_num"].unique())
    cam_sel = st.sidebar.multiselect("Canal", cams, default=cams)
    df = df[df["cam_num"].isin(cam_sel)]

    choice = st.sidebar.radio(
        "Filtrer", ["Toutes", "Sûres", "Douteuses (taille)", "Sans contrepartie", "Tags incohérents"], index=0
    )
    by_id = df.groupby("chataigne_id").first()
    paired = ~by_id["missing_pair"]
    if choice == "Sûres":
        keep = by_id[paired & ~by_id["low_confidence"] & ~by_id["secondary_mismatch"]].index
    elif choice == "Douteuses (taille)":
        keep = by_id[paired & by_id["low_confidence"]].index
    elif choice == "Sans contrepartie":
        keep = by_id[by_id["missing_pair"]].index
    elif choice == "Tags incohérents":
        keep = by_id[paired & by_id["secondary_mismatch"]].index
    else:
        keep = by_id.index
    df = df[df["chataigne_id"].isin(keep)]

    chataigne_ids = sorted(df["chataigne_id"].unique())
    st.write(f"**{len(chataigne_ids)}** châtaigne(s) sur ce filtre.")
    if not chataigne_ids:
        return

    batch = st.sidebar.selectbox("Par page", [12, 24, 48, 96], index=1)
    n_pages = max(1, -(-len(chataigne_ids) // batch))
    key = f"gal_{run_sel}"
    st.session_state.setdefault(key, 0)
    st.session_state[key] = max(0, min(st.session_state[key], n_pages - 1))

    nav = st.columns([1, 2, 1])
    if nav[0].button("⬅️ Précédent", disabled=st.session_state[key] == 0):
        st.session_state[key] -= 1
        st.rerun()
    nav[1].markdown(
        f"<div style='text-align:center;padding-top:.5em'>Page {st.session_state[key]+1} / {n_pages}</div>",
        unsafe_allow_html=True,
    )
    if nav[2].button("Suivant ➡️", disabled=st.session_state[key] >= n_pages - 1):
        st.session_state[key] += 1
        st.rerun()

    start = st.session_state[key] * batch
    end = min(start + batch, len(chataigne_ids))
    st.caption(f"Châtaignes {start+1} à {end} sur {len(chataigne_ids)}")

    grid = st.columns(3)
    for i, cid in enumerate(chataigne_ids[start:end]):
        group = df[df["chataigne_id"] == cid]
        t_rows = group[group["cam_position"] == "T"]
        b_rows = group[group["cam_position"] == "B"]
        with grid[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{cid}**  {status_of(group.iloc[0])}")
                img_cols = st.columns(2)
                with img_cols[0]:
                    if not t_rows.empty:
                        t = t_rows.iloc[0]
                        st.image(load_thumbnail(t["filename"], max_size=150), use_container_width=True)
                        st.caption(f"T · {t['sample_num']} · {t['label']}")
                    else:
                        st.warning("Pas de Top")
                with img_cols[1]:
                    if not b_rows.empty:
                        b = b_rows.iloc[0]
                        st.image(load_thumbnail(b["filename"], max_size=150), use_container_width=True)
                        st.caption(f"B · {b['sample_num']} · {b['label']}")
                    else:
                        st.warning("Pas de Bottom")


st.sidebar.title("Sélection")
labeler = st.sidebar.text_input("Ton nom / pseudo", value=st.session_state.get("matcher", ""))
st.session_state.matcher = labeler

mode = st.sidebar.radio("Mode", ["Aligner", "Vérifier", "Galerie"])
st.sidebar.markdown("---")

if mode == "Aligner":
    mode_align()
elif mode == "Vérifier":
    mode_review(labeler)
else:
    mode_gallery()
