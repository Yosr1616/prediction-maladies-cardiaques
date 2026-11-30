import os, time, joblib
from datetime import datetime
import numpy as np
import pandas as pd
import gradio as gr
try:
    import spaces
    @spaces.GPU
    def _gpu_placeholder():
        return None
except ImportError:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

bundle = joblib.load(os.path.join(HERE, "modele_final.joblib"))
PIPE = bundle["model"]
SEUIL = 0.5

SEXE = ["Homme", "Femme"]
DOULEUR = [("Angor typique", "Angor typique"),
           ("Angor atypique", "Angor atypique"),
           ("Non angineuse", "Douleur non angineuse"),
           ("Asymptomatique", "Asymptomatique")]
ECG = [("Normal", "Normal"),
       ("Anomalie ST", "Anomalie ST"),
       ("Hypertrophie VG", "Hypertrophie ventriculaire gauche")]
ECG_COURT = {valeur: texte for texte, valeur in ECG}
NON_OUI = ["Non", "Oui"]
PENTE = ["Ascendante", "Plate", "Descendante"]
GLYCEMIE = [("Non (≤ 120)", 0), ("Oui (> 120)", 1)]

try:
    from zoneinfo import ZoneInfo
    FUSEAU = ZoneInfo("Africa/Tunis")
except Exception:
    FUSEAU = None
JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
        "août", "septembre", "octobre", "novembre", "décembre"]
def maintenant():
    return datetime.now(FUSEAU) if FUSEAU else datetime.now()
def date_fr(d):
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"
def categorie_tension(t):
    if t < 120: return "Optimale"
    if t < 130: return "Normale"
    if t < 140: return "Normale haute"
    if t < 160: return "HTA grade 1"
    if t < 180: return "HTA grade 2"
    return "HTA grade 3"

CONSEILS = {
    "Tension élevée": "Réduisez le sel et faites contrôler votre tension régulièrement.",
    "Cholestérol élevé": "Privilégiez fibres, poisson et huiles végétales ; limitez les graisses saturées.",
    "Glycémie à jeun élevée": "Un bilan glycémique (HbA1c) avec votre médecin est recommandé.",
    "Angine à l’effort": "Une douleur à l’effort mérite un avis médical rapide.",
    "Dépression ST": "Faites interpréter ce signe de l’ECG par un cardiologue.",
    "ECG anormal": "Faites interpréter votre ECG par un médecin.",
    "Âge": "Avec l’âge, un suivi cardiovasculaire régulier est recommandé.",
}

def build_row(age, sexe, douleur, tension, chol, glyc, ecg, fcmax, angine, oldpeak, pente):
    return pd.DataFrame([{
        "Âge": age, "Sexe": sexe, "Type de douleur thoracique": douleur,
        "Tension artérielle au repos": tension if tension > 0 else np.nan,
        "Cholestérol": chol if chol > 0 else np.nan,
        "Glycémie à jeun": int(glyc), "ECG au repos": ecg,
        "Fréquence cardiaque maximale": fcmax, "Angine à l’effort": angine,
        "Dépression du segment ST": oldpeak, "Pente du segment ST": pente,
    }])

def risk_flags(age, tension, chol, glyc, ecg, angine, oldpeak):
    flags = []
    if tension >= 140: flags.append(("🩸", "Tension élevée", f"{int(tension)} mm Hg"))
    if chol >= 240: flags.append(("🧈", "Cholestérol élevé", f"{int(chol)} mg/dl"))
    if int(glyc) == 1: flags.append(("🍬", "Glycémie à jeun élevée", "> 120 mg/dl"))
    if angine == "Oui": flags.append(("💔", "Angine à l’effort", "oui"))
    if oldpeak >= 1: flags.append(("📉", "Dépression ST", f"{oldpeak:.1f}"))
    if ecg != "Normal": flags.append(("📈", "ECG anormal", ECG_COURT.get(ecg, ecg)))
    if age >= 60: flags.append(("⏳", "Âge", f"{int(age)} ans"))
    return flags

ENCOURAGEMENTS = {
    "faible": ("", "Excellent résultat !", "Votre profil ne montre aucun signal d’alerte. Continuez ainsi : activité physique régulière, alimentation équilibrée et bon sommeil sont vos meilleurs alliés."),
    "faible_attention": ("", "Résultat encourageant", "Le score est sous le seuil du modèle. Quelques points d’attention restent affichés : parlez-en à votre médecin et gardez de bonnes habitudes de vie."),
    "modere": ("", "Bon réflexe de vous informer !", "Quelques ajustements simples peuvent faire une vraie différence. Parlez-en à votre médecin lors de votre prochain rendez-vous, vous avez déjà fait le plus dur : prendre soin de vous."),
    "eleve": ("", "Ne vous découragez pas", "Ce résultat est une alerte, pas une fatalité. Consultez un médecin pour un bilan complet : beaucoup de facteurs de risque sont modifiables et agir tôt change beaucoup de choses."),
}
def build_popup(score, label, color, emoji, tone, date_txt=""):
    icon, title, text = ENCOURAGEMENTS[tone]
    sparkles = "".join(f'<span class="spark" style="left:{(i*37)%100}%;animation-delay:{(i*0.27)%2.4:.2f}s;background:{["#e5484d","#f59e0b","#2e9e6b","#e0932b"][i%4]}"></span>' for i in range(14))
    return f"""<div class="pop-overlay" onclick="if(event.target===this)this.remove()"><div class="pop-card" style="--c:{color}"><div class="sparks">{sparkles}</div><button class="pop-close" onclick="this.closest('.pop-overlay').remove()">✕</button><div class="pop-emoji">{icon}</div><h2 class="pop-title">{title}</h2><div class="pop-pct">{score*100:.1f}<small>%</small></div><div class="lbl">{emoji} {label}</div><div class="pop-date">📅 {date_txt}</div><p class="pop-text">{text}</p><button class="pop-ok" onclick="this.closest('.pop-overlay').remove()">Continuer</button></div></div>"""

# ===== HISTORIQUE EN TABLEAU (affiché directement, toujours visible) =====
HIST_COLS = ["Date", "Heure", "Âge", "Sexe", "Tension (mm Hg)", "Cholestérol (mg/dl)", "FC max (bpm)", "Score (%)", "Résultat"]
def hist_to_table(hist):
    if not hist: return pd.DataFrame(columns=HIST_COLS)
    rows = [[h.get("date",""), h.get("heure",""), h.get("age",""), h.get("sexe",""), h.get("tension",""), h.get("chol",""), h.get("fcmax",""), f"{h.get('score',0)*100:.1f} %", f"{h.get('emoji','')} {h.get('label','')}"] for h in reversed(hist)]
    return pd.DataFrame(rows, columns=HIST_COLS)
def build_hist_stats(hist):
    # Affiche toujours les statistiques, même avec 0 analyse
    scores = [h["score"] * 100 for h in hist]
    dernier = hist[-1]["score"] * 100 if hist else 0
    moyen = sum(scores) / len(scores) if scores else 0
    nb_eleve = sum(1 for h in hist if "élevé" in h["label"])
    nb_modere = sum(1 for h in hist if "modéré" in h["label"])
    nb_faible = sum(1 for h in hist if "faible" in h["label"])
    return f'''<div class="hist-stats">
      <div class="chip"><small>Analyses</small><b>{len(hist)}</b></div>
      <div class="chip"><small>Dernier score</small><b>{dernier:.1f} %</b></div>
      <div class="chip"><small>Score moyen</small><b>{moyen:.1f} %</b></div>
      <div class="chip"><small>🔴 Élevé</small><b>{nb_eleve}</b></div>
      <div class="chip"><small>🟠 Modéré</small><b>{nb_modere}</b></div>
      <div class="chip"><small>🟢 Faible</small><b>{nb_faible}</b></div>
    </div>'''
def export_csv(hist):
    if not hist: return None
    path = os.path.join(HERE, "historique_analyses.csv")
    hist_to_table(hist).to_csv(path, index=False, encoding="utf-8-sig")
    return path
def clear_history():
    return [], hist_to_table([]), build_hist_stats([]), None

def predire(age, sexe, douleur, tension, chol, glyc, ecg, fcmax, angine, oldpeak, pente, hist=None):
    hist = list(hist or [])
    row = build_row(age, sexe, douleur, tension, chol, glyc, ecg, fcmax, angine, oldpeak, pente)
    score = float(PIPE.predict_proba(row)[0, 1]); thr = SEUIL
    flags = risk_flags(age, tension, chol, glyc, ecg, angine, oldpeak)
    if score >= thr:
        label, color, emoji, tone = "Risque élevé", "#e5484d", "🔴", "eleve"; msg = "Le modèle classe ce profil à risque. Un bilan cardiovasculaire est conseillé."
    elif score >= 0.6 * thr:
        label, color, emoji, tone = "Risque modéré", "#e0932b", "🟠", "modere"; msg = "Profil proche du seuil d'alerte. Un suivi médical régulier est conseillé."
    else:
        label, color, emoji = "Risque faible", "#2e9e6b", "🟢"
        if flags: tone = "faible_attention"; msg = "Score sous le seuil du modèle, mais des points d'attention restent à surveiller."
        else: tone = "faible"; msg = "Aucun signal d'alerte détecté. Gardez de bonnes habitudes de vie."
    C = 2 * np.pi * 80; off = C * (1 - min(score, 1.0)); thr_angle = min(thr, 1.0) * 360
    flags_html = "".join(f'<div class="flag" style="animation-delay:{i*0.07:.2f}s"><span class="fi">{ic}</span><div><b>{t}</b><small>{v}</small></div></div>' for i, (ic, t, v) in enumerate(flags)) if flags else '<div class="flag ok"><span class="fi">✨</span><div><b>Aucun facteur majeur</b><small>Profil équilibré</small></div></div>'
    now = maintenant(); date_txt = f"{date_fr(now)} · {now:%H:%M}"
    fc_th = 208 - 0.7 * age; fc_pct = fcmax / fc_th * 100
    chips_html = f'<div class="chip"><small>Tension</small><b>{categorie_tension(tension)}</b></div><div class="chip"><small>FC max théorique</small><b>{fc_th:.0f} bpm</b></div><div class="chip"><small>FC atteinte</small><b>{fc_pct:.0f} %</b></div>'
    conseils = [CONSEILS[t] for _, t, _ in flags if t in CONSEILS][:3]
    conseils_html = ('<div class="flags-title">Conseils</div><ul class="tips">' + "".join(f"<li>{c}</li>" for c in conseils) + "</ul>") if conseils else ""
    prev = hist[-1] if hist else None
    hist.append({"date": date_fr(now), "heure": f"{now:%H:%M:%S}", "age": int(age), "sexe": sexe, "tension": int(tension), "chol": int(chol), "fcmax": int(fcmax), "score": score, "label": label, "emoji": emoji, "color": color})
    hist = hist[-50:]
    trend_html = ""
    if prev is not None:
        delta = (score - prev["score"]) * 100; arrow = "▲" if delta > 0.05 else ("▼" if delta < -0.05 else "＝")
        trend_html = f'<div class="trend">{arrow} {delta:+.1f} pts par rapport à l’analyse précédente</div>'
    result_html = f"""<div class="result" style="--c:{color}"><div class="stamp">📅 {date_txt}</div><div class="ring-wrap"><svg viewBox="0 0 200 200" class="ring"><circle cx="100" cy="100" r="80" class="track"/><circle cx="100" cy="100" r="80" class="prog" style="stroke:{color};stroke-dasharray:{C:.2f};stroke-dashoffset:{off:.2f}" transform="rotate(-90 100 100)"/><line x1="100" y1="6" x2="100" y2="34" class="thr" transform="rotate({thr_angle:.1f} 100 100)"/></svg><div class="ring-center"><div class="pct">{score*100:.1f}<small>%</small></div></div></div><div class="lbl">{emoji} {label}</div><div class="legend"><span class="tick"></span> Seuil de décision : {thr*100:.0f}%</div>{trend_html}<p class="msg">{msg}</p><div class="flags-title">Points d'attention</div><div class="flags">{flags_html}</div>{conseils_html}<div class="flags-title">Indicateurs</div><div class="chips">{chips_html}</div></div>"""
    return result_html, build_popup(score, label, color, emoji, tone, date_txt), hist

EMPTY = '<div class="result idle"><div class="idle-heart">🫀</div><p class="idle-title">Prêt pour l\'analyse</p><p class="idle-text">Renseignez le profil puis cliquez sur <b>« Calculer le risque »</b>.</p></div>'
LOADING = '<div class="result idle"><div class="idle-heart busy">🫀</div><p class="idle-title">Analyse en cours…</p><div class="dots"><span></span><span></span><span></span></div></div>'
def show_loading(): return LOADING, ""
def compute(*args):
    time.sleep(0.6)
    r, p, h = predire(*args)
    return r, p, h, hist_to_table(h), build_hist_stats(h)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html,body{height:100%;margin:0;overflow:hidden !important}
.gradio-container{height:100vh !important;min-height:0 !important;overflow:hidden !important;max-width:100% !important;width:100% !important;margin:0 !important;padding:0 !important;font-family:'Inter',sans-serif !important;background:radial-gradient(circle at 8% 8%,rgba(244,63,94,.10),transparent 36%),radial-gradient(circle at 92% 12%,rgba(245,158,11,.16),transparent 40%),radial-gradient(circle at 50% 100%,rgba(16,185,129,.10),transparent 45%),#f7f1e5 !important}
.gradio-container .main,.gradio-container .contain{height:100% !important;min-height:0 !important;max-width:100% !important;padding:0 !important;gap:0 !important;overflow:hidden !important}
footer{display:none !important}
#topwrap{padding:0 !important;margin:0 !important;border:none !important;background:none !important;box-shadow:none !important}
#topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:10px 22px;background:rgba(255,252,245,.8);backdrop-filter:blur(14px);border-bottom:1px solid #eadfca;position:relative;overflow:hidden;box-shadow:0 4px 20px rgba(120,90,40,.07)}
#topbar .brand{display:flex;align-items:center;gap:12px}
#topbar .logo{font-size:1.6rem;animation:beat 1.2s infinite;filter:drop-shadow(0 4px 8px rgba(229,72,77,.4))}
#topbar h1{font-size:1.25rem;margin:0;font-weight:800;line-height:1.2;background:linear-gradient(90deg,#e5484d,#d9480f,#c2255c);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
#topbar .live{display:flex;align-items:center;gap:8px;font-size:.72rem;color:#7a2e2e;font-weight:600;background:rgba(229,72,77,.10);border:1px solid rgba(229,72,77,.35);padding:5px 12px;border-radius:99px}
#topbar .dot{width:8px;height:8px;border-radius:50%;background:#e5484d;animation:blink 1.2s infinite}
#topbar .ecg{position:absolute;left:0;bottom:0;width:100%;height:30px;opacity:.28;pointer-events:none}
#topbar .ecg polyline{fill:none;stroke:#e5484d;stroke-width:2;stroke-dasharray:1200;animation:ecg 3.5s linear infinite}
#tabs{padding:0 16px 12px !important;background:transparent !important;border:none !important;box-shadow:none !important}
#tabs .tab-nav{gap:6px !important;border-bottom:1px solid #eadfca !important;padding:8px 0 0 !important}
#tabs .tab-nav button{font-weight:700 !important;font-size:.82rem !important;color:#7a6a58 !important;border:1px solid transparent !important;border-bottom:none !important;border-radius:12px 12px 0 0 !important;padding:8px 18px !important;background:transparent !important}
#tabs .tab-nav button[aria-selected="true"]{background:rgba(255,255,255,.85) !important;color:#2b2118 !important;border-color:#eadfca !important}
#tabs .tabitem{padding:10px 0 0 !important}
#dash{display:grid !important;grid-template-columns:repeat(4,minmax(0,1fr)) !important;flex-wrap:nowrap !important;align-items:stretch !important;gap:12px !important;padding:0 !important;margin:0 !important;height:calc(100vh - 165px) !important;max-width:none !important;box-sizing:border-box}
#dash>div{min-width:0 !important;width:auto !important;height:100%;margin:0 !important}
.col-stack{height:100%;display:flex !important;flex-direction:column !important;gap:10px !important;min-height:0}
.col-stack>.panel{flex:1 1 0;min-height:0;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-start}
.panel{background:rgba(255,255,255,.8) !important;border:1px solid #eadfca !important;border-radius:16px !important;padding:10px 14px !important;backdrop-filter:blur(10px);box-shadow:0 8px 24px rgba(120,90,40,.10);margin:0 !important;transition:border-color .3s ease,box-shadow .3s ease;animation:fadeUp .6s cubic-bezier(.2,.8,.2,1) both}
.panel:hover{border-color:rgba(229,72,77,.4) !important;box-shadow:0 12px 30px rgba(229,72,77,.12)}
.panel .block,.panel>div{background:transparent !important;border:none !important;box-shadow:none !important}
.panel .block{padding:3px 0 !important}.panel .form{gap:6px !important}.panel label span{font-size:.78rem !important}
.col-stack>#bilan{overflow-y:auto !important;overflow-x:hidden !important;scrollbar-width:thin;scrollbar-color:#e5484d #f3ebdb}
#bilan>*{flex-shrink:0}#bilan .block,#bilan .form,#bilan .row{overflow:visible !important}
#dash,#dash>div,.col-stack,.col-stack>.panel:not(#bilan),.col-stack>.panel:not(#bilan) .block,.col-stack>.panel:not(#bilan) .form,.col-stack>.panel:not(#bilan) .wrap,#out-card,#out-card .prose,#out-card .html-container{overflow:hidden !important;scrollbar-width:none}
#bilan::-webkit-scrollbar{width:6px}#bilan::-webkit-scrollbar-track{background:#f3ebdb;border-radius:99px}#bilan::-webkit-scrollbar-thumb{background:#e5484d;border-radius:99px}
.ph{display:flex;align-items:center;gap:8px;font-weight:800;font-size:.76rem;letter-spacing:.08em;text-transform:uppercase;color:#2b2118;padding:0 0 6px;border-bottom:1px solid #eadfca;margin-bottom:4px}
.ph .ico{display:grid;place-items:center;width:28px;height:28px;border-radius:9px;font-size:.95rem;background:linear-gradient(135deg,rgba(244,63,94,.18),rgba(245,158,11,.25))}
button#calc-btn,#calc-btn>button{width:100%;padding:12px 16px !important;font-size:.95rem !important;font-weight:800 !important;letter-spacing:.03em;color:#fff !important;border:none !important;border-radius:14px !important;background:linear-gradient(135deg,#f43f5e 0%,#f97316 100%) !important;box-shadow:0 10px 24px rgba(244,63,94,.35);cursor:pointer;flex:0 0 auto;transition:transform .2s ease,box-shadow .2s ease,filter .2s ease;animation:pulseBtn 2.4s ease-in-out infinite}
button#calc-btn:hover,#calc-btn>button:hover{transform:translateY(-2px) scale(1.02);filter:brightness(1.07);box-shadow:0 16px 32px rgba(244,63,94,.45)}
#result-col{gap:10px !important}
#out-card{flex:1 1 0 !important;min-height:0;justify-content:center;align-items:stretch}
#out-card>*{width:100%}
#out-card .prose,#out-card .html-container{height:100%;display:flex;flex-direction:column;justify-content:center}
.result{text-align:center;color:#2b2118;padding:2px 0}.result.idle{padding:20px 6px}
.idle-heart{font-size:3.2rem;animation:beat 1.6s infinite;filter:drop-shadow(0 6px 10px rgba(229,72,77,.35))}.idle-heart.busy{animation:beat .6s infinite}
.idle-title{margin:10px 0 4px;font-weight:800;font-size:1rem;color:#2b2118}.idle-text{margin:0 auto;max-width:240px;font-size:.82rem;line-height:1.5;color:#7a6a58}
.dots{display:flex;justify-content:center;gap:6px;margin-top:10px}.dots span{width:9px;height:9px;border-radius:50%;background:#e5484d;animation:bounce 1s infinite ease-in-out}.dots span:nth-child(2){animation-delay:.15s}.dots span:nth-child(3){animation-delay:.3s}
.ring-wrap{position:relative;width:min(170px,25vh);height:min(170px,25vh);margin:2px auto}.ring-wrap::before{content:"";position:absolute;inset:16px;border-radius:50%;background:radial-gradient(circle,var(--c) 0%,transparent 70%);opacity:.22;animation:glow 2.4s ease-in-out infinite}
.ring{width:100%;height:100%;position:relative}.ring .track{fill:none;stroke:rgba(43,33,24,.09);stroke-width:14}.ring .prog{fill:none;stroke-width:14;stroke-linecap:round;filter:drop-shadow(0 3px 6px var(--c));animation:fillring 1.2s cubic-bezier(.2,.8,.2,1)}.ring .thr{stroke:#2b2118;stroke-width:3;stroke-linecap:round}
.ring-center{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.pct{font-size:clamp(1.9rem,4.2vh,2.7rem);font-weight:800;line-height:1;color:var(--c);animation:pop .6s ease}.pct small{font-size:1rem;opacity:.8}
.lbl{display:inline-block;font-weight:800;padding:6px 18px;border-radius:99px;margin:4px 0 4px;font-size:.88rem;color:#fff;background:var(--c);box-shadow:0 8px 20px var(--c);animation:pop .5s ease}
.legend{font-size:.7rem;color:#7a6a58;display:flex;align-items:center;justify-content:center;gap:6px}.legend .tick{width:3px;height:11px;background:#2b2118;border-radius:2px}
.msg{margin:6px 4px;font-weight:600;font-size:.8rem;line-height:1.4;color:#4a3b2c}
.flags-title{font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;color:#7a6a58;margin:4px 0 5px;text-align:left}
.flags{display:grid;grid-template-columns:1fr 1fr;gap:6px;text-align:left}
.flag{display:flex;gap:6px;align-items:center;padding:5px 8px;border-radius:10px;background:#fffdf8;border:1px solid #eadfca;animation:fadeUp .5s both}.flag.ok{grid-column:1/-1;border-color:rgba(46,158,107,.5)}.flag .fi{font-size:.95rem}.flag b{display:block;font-size:.72rem;color:#2b2118;line-height:1.2}.flag small{font-size:.64rem;color:#7a6a58}
#disclaimer{text-align:center;color:#8a7a66;font-size:.68rem;line-height:1.35;padding:0}
#popup-host{position:fixed !important;inset:0 !important;z-index:9999 !important;pointer-events:none !important;background:none !important;border:none !important;box-shadow:none !important;padding:0 !important;margin:0 !important;min-height:0 !important;height:auto !important;width:auto !important}
#popup-host>*{pointer-events:none}#popup-host .pop-overlay{pointer-events:auto}
.pop-overlay{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(43,33,24,.45);backdrop-filter:blur(6px);padding:16px;animation:fadeIn .3s ease both}
.pop-card{position:relative;overflow:hidden;width:min(420px,92vw);text-align:center;background:linear-gradient(180deg,#fffdf8 0%,#fbf5ea 100%);border:1px solid #eadfca;border-radius:24px;padding:28px 26px 24px;box-shadow:0 30px 80px rgba(43,33,24,.35);animation:popIn .55s cubic-bezier(.2,.9,.25,1.15) both}
.pop-card::before{content:"";position:absolute;left:0;right:0;top:0;height:6px;background:var(--c);border-radius:24px 24px 0 0}
.pop-close{position:absolute;top:12px;right:12px;width:32px;height:32px;border-radius:50%;border:none;background:rgba(43,33,24,.06);color:#5b4b3a;font-size:.9rem;cursor:pointer;z-index:2}
.pop-emoji{font-size:3.4rem;animation:bounceIn .8s .15s both}.pop-title{margin:8px 0 4px;font-size:1.25rem;font-weight:800;color:#2b2118}
.pop-pct{font-size:3rem;font-weight:800;line-height:1;color:var(--c);margin:6px 0 4px;animation:pop .6s .2s both}.pop-pct small{font-size:1.1rem;opacity:.8}
.pop-text{margin:14px 4px 18px;font-size:.9rem;line-height:1.55;color:#4a3b2c;font-weight:500}
.pop-ok{width:100%;padding:12px;border:none;border-radius:14px;cursor:pointer;font-weight:800;font-size:.92rem;color:#fff;background:linear-gradient(135deg,#f43f5e 0%,#f97316 100%);box-shadow:0 10px 22px rgba(244,63,94,.35)}
.sparks{position:absolute;inset:0;pointer-events:none;overflow:hidden}.spark{position:absolute;bottom:-12px;width:7px;height:7px;border-radius:50%;opacity:0;animation:rise 2.6s ease-out infinite}
.panel .styler,.panel .form,.panel .block,.panel .row,.panel .column,.panel .gap,.panel>div,.panel .html-container,.panel .prose{background:transparent !important;border:none !important;box-shadow:none !important;border-radius:0 !important}
.panel .styler{padding:0 !important;gap:2px !important;margin:0 !important}.panel .form{gap:2px !important;padding:0 !important;margin:0 !important}.panel .block{padding:2px 0 !important;margin:0 !important;min-width:0 !important}.panel{padding:8px 12px !important}
.ph{flex:0 0 auto !important;padding:0 0 4px !important;margin:0 0 2px !important;font-size:.7rem !important}.ph .ico{width:24px !important;height:24px !important;font-size:.85rem !important}
.panel label span,.panel .block-title,.panel .head span{font-size:.74rem !important;line-height:1.2 !important}
.panel input[type=number]{height:26px !important;padding:0 6px !important;font-size:.76rem !important;min-width:0 !important;width:62px !important}
.panel .head{gap:4px !important;margin:0 !important;flex-wrap:nowrap !important;align-items:center !important}.panel .slider_input_container{margin-top:0 !important}.panel input[type=range]{margin:2px 0 !important}.panel .wrap{gap:4px !important}.panel .wrap label{padding:4px 10px !important;min-height:0 !important}.panel .reset-button{padding:0 !important;width:16px !important;height:16px !important}
.col-stack>#symptomes{flex:0 0 auto !important;overflow:visible !important}.col-stack>#bilan{flex:1 1 0 !important;min-height:60px !important;overflow-y:auto !important;overflow-x:hidden !important}
#out-card{padding:8px 10px !important}.result.idle{padding:6px !important}.idle-heart{font-size:2.2rem !important}.idle-title{margin:6px 0 2px !important;font-size:.9rem !important}.idle-text{font-size:.74rem !important}.ring-wrap{width:min(120px,20vh) !important;height:min(120px,20vh) !important}.flags{gap:4px !important}.flag{padding:3px 6px !important}.msg{margin:3px 2px !important;font-size:.74rem !important}#calc-btn,button#calc-btn{padding:9px 12px !important}
@media (max-height:700px) and (min-width:901px){.gradio-container{zoom:.8;height:calc(100vh/.8) !important}#dash{height:calc(100vh/.8 - 165px) !important}#hist-page{height:calc(100vh/.8 - 165px) !important}}
@keyframes beat{0%,100%{transform:scale(1)}15%{transform:scale(1.18)}30%{transform:scale(1)}45%{transform:scale(1.12)}}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.2}}@keyframes ecg{from{stroke-dashoffset:1200}to{stroke-dashoffset:0}}
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes popIn{0%{opacity:0;transform:translateY(30px) scale(.9)}100%{opacity:1;transform:none}}@keyframes bounceIn{0%{transform:scale(.3);opacity:0}60%{transform:scale(1.15);opacity:1}100%{transform:scale(1)}}
@keyframes rise{0%{transform:translateY(0) scale(.6);opacity:0}15%{opacity:.9}100%{transform:translateY(-320px) scale(1.1);opacity:0}}@keyframes fillring{from{stroke-dashoffset:502.65}}
@keyframes glow{0%,100%{transform:scale(.92);opacity:.16}50%{transform:scale(1.05);opacity:.32}}@keyframes pop{0%{transform:scale(.85);opacity:0}100%{transform:scale(1);opacity:1}}
@keyframes bounce{0%,80%,100%{transform:scale(.5);opacity:.4}40%{transform:scale(1);opacity:1}}@keyframes pulseBtn{0%,100%{box-shadow:0 10px 24px rgba(244,63,94,.35)}50%{box-shadow:0 10px 36px rgba(249,115,22,.55)}}
@media (max-width:900px){html,body,.gradio-container{height:auto !important;overflow:auto !important}.gradio-container .main,.gradio-container .contain{height:auto !important;overflow:visible !important}#dash{height:auto !important;grid-template-columns:1fr !important}#dash>div{height:auto}.col-stack{height:auto}.col-stack>.panel{flex:none}#out-card{min-height:320px}#topbar{flex-direction:column;align-items:flex-start}#hist-page{height:auto !important;max-height:none !important}#hist-table{overflow-x:auto !important;-webkit-overflow-scrolling:touch}#hist-table table{min-width:760px}}
#result-col #out-card{display:block !important;min-height:0 !important;overflow-y:auto !important;overflow-x:hidden !important;scrollbar-width:none;-ms-overflow-style:none;-webkit-overflow-scrolling:touch}
#result-col #out-card::-webkit-scrollbar{display:none}
#result-col #out-card>*,#result-col #out-card .block,#result-col #out-card .prose,#result-col #out-card .html-container{height:auto !important;min-height:0 !important;overflow:visible !important;display:block !important;flex:none !important}
.panel{transition:transform 240ms ease,box-shadow 240ms ease,border-color 240ms ease !important;transform:translateY(0)}
.panel:hover,.panel:focus-within{transform:translateY(-3px);border-color:#d8b98e !important;box-shadow:0 14px 32px rgba(120,90,40,.20) !important}
.panel .block{transition:background-color 220ms ease,box-shadow 220ms ease,transform 220ms ease !important}
.panel .block:focus-within{background:#f8edda !important;border-radius:12px !important;box-shadow:inset 0 0 0 1px #e8d2b1 !important}
@media (prefers-reduced-motion:reduce){.panel,.panel .block{transition:none !important;transform:none !important}}
.panel input[type=radio]:not(:checked){appearance:none !important;-webkit-appearance:none !important;width:14px !important;height:14px !important;border-radius:50% !important;background:#3d7f9e !important;border:2px solid #3d7f9e !important;box-shadow:none !important;cursor:pointer}
.panel input[type=radio]:not(:checked):hover{filter:brightness(1.12)}
.panel input[type=radio]:not(:checked):active,.panel input[type=radio]:not(:checked):focus,.panel input[type=radio]:not(:checked):focus-visible{background:#3d7f9e !important;border:2px solid #3d7f9e !important;outline:none !important;box-shadow:0 0 0 3px rgba(61,127,158,.30) !important}
.panel input[type=radio]:checked,.panel input[type=radio]:checked:hover,.panel input[type=radio]:checked:focus,.panel input[type=radio]:checked:active{background-color:#e5484d !important;border:2px solid #e5484d !important;outline:none !important;box-shadow:none !important}
:root,.dark,.gradio-container{--slider-color:#3d7f9e;--color-accent:#3d7f9e}
html body .gradio-container .panel input[type=range]{accent-color:#3d7f9e !important;-webkit-appearance:none !important;appearance:none !important;height:6px !important;border-radius:99px !important;background-color:#e6dcc7 !important;background-image:linear-gradient(#3d7f9e,#3d7f9e) !important;background-repeat:no-repeat !important;outline:none !important;cursor:pointer}
html body .gradio-container .panel input[type=range]::-webkit-slider-thumb{-webkit-appearance:none !important;appearance:none !important;width:16px !important;height:16px !important;border-radius:50% !important;background:#3d7f9e !important;border:2px solid #fff !important;box-shadow:0 1px 4px rgba(61,127,158,.55) !important;cursor:pointer}
html body .gradio-container .panel input[type=range]::-moz-range-track{background:#e6dcc7 !important;height:6px !important;border-radius:99px !important}
html body .gradio-container .panel input[type=range]::-moz-range-progress{background:#3d7f9e !important;height:6px !important;border-radius:99px !important}
html body .gradio-container .panel input[type=range]::-moz-range-thumb{width:16px !important;height:16px !important;border-radius:50% !important;background:#3d7f9e !important;border:2px solid #fff !important;cursor:pointer}
html body .gradio-container .panel input[type=number]:focus{border-color:#3d7f9e !important;box-shadow:0 0 0 2px rgba(61,127,158,.25) !important;outline:none !important}
#topbar .right{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
#topbar .clock{font-size:.72rem;font-weight:600;color:#5b4b3a;white-space:nowrap;background:rgba(255,255,255,.7);border:1px solid #eadfca;padding:5px 12px;border-radius:99px}
.stamp{font-size:.66rem;color:#8a7a66;margin:0 0 2px}.trend{font-size:.7rem;font-weight:700;color:#4a3b2c;margin:2px 0}
.chips{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin:2px 0 4px}.chip{background:#fffdf8;border:1px solid #eadfca;border-radius:10px;padding:4px;text-align:center}.chip small{display:block;font-size:.58rem;color:#7a6a58;line-height:1.15}.chip b{display:block;font-size:.72rem;color:#2b2118;line-height:1.25}
.tips{margin:0 0 4px;padding-left:16px;text-align:left;font-size:.7rem;color:#4a3b2c;line-height:1.4}.pop-date{font-size:.72rem;color:#8a7a66;margin-top:6px}
.mini-row{gap:6px !important;flex-wrap:wrap !important}
.mini-btn{flex:1 1 90px !important;min-width:0 !important;padding:6px 8px !important;font-size:.7rem !important;font-weight:700 !important;border-radius:10px !important;background:#fffdf8 !important;border:1px solid #eadfca !important;color:#2b2118 !important;cursor:pointer}
.mini-btn:hover{border-color:#e5484d !important;transform:translateY(-1px)}
/* ===== Historique ===== */
#hist-page{height:calc(100vh - 165px) !important;max-width:1100px !important;margin:0 auto !important;overflow-y:auto !important;overflow-x:hidden !important;scrollbar-width:thin;scrollbar-color:#e5484d #f3ebdb}
#hist-page::-webkit-scrollbar{width:6px}#hist-page::-webkit-scrollbar-track{background:#f3ebdb;border-radius:99px}#hist-page::-webkit-scrollbar-thumb{background:#e5484d;border-radius:99px}
.hist-stats{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;margin:6px 0 10px}
#hist-table{background:#ffffff !important}
#hist-table table{font-size:.78rem !important}
/* Historique : tableau blanc même en thème sombre */
#hist-table,
#hist-table *,
#hist-table table,
#hist-table thead,
#hist-table tbody,
#hist-table tr,
#hist-table th,
#hist-table td,
#hist-table [role="grid"],
#hist-table [role="row"],
#hist-table [role="columnheader"],
#hist-table [role="gridcell"],
#hist-table .wrap,
#hist-table .cell-wrap{
  background:#ffffff !important;
  background-color:#ffffff !important;
  color:#2b2118 !important;
  border-color:#eadfca !important;
}
#hist-table th,
#hist-table [role="columnheader"]{
  font-weight:800 !important;
  background:#fffdf8 !important;
  color:#2b2118 !important;
}
#hist-table tr:hover,
#hist-table tr:hover *,
#hist-table [role="row"]:hover,
#hist-table [role="row"]:hover *{
  background:#fffaf0 !important;
}
/* Sécurité supplémentaire : toute la page Historique en blanc */
#hist-page .block,
#hist-page .html-container,
#hist-page .prose,
#hist-page table{
  background:#ffffff !important;
  color:#2b2118 !important;
}
.hist-actions{gap:8px !important;margin-top:10px}
"""
_c = dict(body_background_fill="#f7f1e5",body_text_color="#2b2118",body_text_color_subdued="#7a6a58",background_fill_primary="#fffdf8",background_fill_secondary="#f3ebdb",block_background_fill="rgba(255,255,255,0.7)",block_border_color="#eadfca",block_label_text_color="#5b4b3a",block_title_text_color="#2b2118",border_color_primary="#e3d6bd",input_background_fill="#fffdf8",slider_color="#e5484d",checkbox_label_background_fill="#ffffff",checkbox_label_background_fill_selected="#e5484d",checkbox_label_text_color="#2b2118",checkbox_label_text_color_selected="#ffffff",checkbox_background_color_focus="#3d7f9e",checkbox_border_color_focus="#3d7f9e")
theme = gr.themes.Base(primary_hue="rose", neutral_hue="stone", radius_size="lg", spacing_size="sm", text_size="sm").set(**_c, **{k+"_dark": v for k,v in _c.items()})
def header(icon, title): return gr.HTML(f'<div class="ph"><span class="ico">{icon}</span>{title}</div>')

with gr.Blocks(theme=theme, css=CSS, title="Prédiction de maladie cardiaque") as demo:
    gr.HTML(f'''<div id="topbar"><div class="brand"><span class="logo">❤️</span><div><h1>Prédiction de maladie cardiaque</h1></div></div><div class="right"><span class="clock">📅 <span id="clock-date">{date_fr(maintenant())}</span> · 🕒 <span id="clock-time">--:--:--</span></span><span class="live"><span class="dot"></span>Analyse à la demande</span></div><svg class="ecg" viewBox="0 0 1200 36" preserveAspectRatio="none"><polyline points="0,20 200,20 230,20 245,4 260,34 275,20 420,20 600,20 630,20 645,4 660,34 675,20 820,20 1000,20 1030,20 1045,4 1060,34 1075,20 1200,20"/></svg></div>''', elem_id="topwrap")

    hist = gr.State([])
    with gr.Tabs(elem_id="tabs"):
        # ============ PAGE 1 : PRÉDICTION ============
        with gr.TabItem("🫀 Prédiction"):
            with gr.Row(elem_id="dash"):
                # ---- Colonne 1 : Profil (initial, sans Profils d'exemple) ----
                with gr.Column(scale=1, min_width=0, elem_classes="col-stack"):
                    with gr.Group(elem_classes="panel"):
                        header("👤", "Profil")
                        sexe = gr.Radio(SEXE, value="Homme", label="Sexe")
                        age = gr.Slider(18, 100, value=55, step=1, label="Âge (ans)")
                        tension = gr.Slider(70, 200, value=120, step=1, label="Tension au repos (mm Hg)")
                        fcmax = gr.Slider(60, 200, value=140, step=1, label="Fréquence cardiaque maximale (bpm)")
                with gr.Column(scale=1, min_width=0, elem_classes="col-stack"):
                    with gr.Group(elem_classes="panel", elem_id="symptomes"):
                        header("🩺", "Symptômes")
                        douleur = gr.Radio(DOULEUR, value="Asymptomatique", label="Type de douleur thoracique")
                        angine = gr.Radio(NON_OUI, value="Non", label="Angine à l’effort")
                    with gr.Group(elem_classes="panel", elem_id="bilan"):
                        header("🧪", "Bilan sanguin")
                        chol = gr.Slider(100, 400, value=200, step=1, label="Cholestérol (mg/dl)")
                        glyc = gr.Radio(GLYCEMIE, value=0, label="Glycémie à jeun > 120 mg/dl")
                with gr.Column(scale=1, min_width=0, elem_classes="col-stack"):
                    with gr.Group(elem_classes="panel"):
                        header("📈", "Électrocardiogramme")
                        ecg = gr.Radio(ECG, value="Normal", label="ECG au repos")
                        oldpeak = gr.Slider(-2, 6, value=1.0, step=0.1, label="Dépression du segment ST")
                        pente = gr.Radio(PENTE, value="Plate", label="Pente du segment ST")
                with gr.Column(scale=1, min_width=0, elem_id="result-col", elem_classes="col-stack"):
                    btn = gr.Button("🫀  Calculer le risque", elem_id="calc-btn")
                    with gr.Group(elem_classes="panel", elem_id="out-card"):
                        out = gr.HTML(EMPTY)
                    gr.HTML('<div id="disclaimer">⚠️ Outil pédagogique. Ce n\'est pas un diagnostic médical.</div>')

        # ============ PAGE 2 : HISTORIQUE (tableau blanc, affiché directement) ============
        with gr.TabItem("📋 Historique"):
            with gr.Group(elem_classes="panel", elem_id="hist-page"):
                header("📋", "Historique des analyses")
                hist_stats = gr.HTML(build_hist_stats([]))
                hist_table = gr.Dataframe(
                    value=hist_to_table([]),
                    headers=HIST_COLS,
                    interactive=False,
                    elem_id="hist-table",
                    max_height=420,
                )
                with gr.Row(elem_classes="hist-actions"):
                    btn_clear = gr.Button("🗑 Effacer l'historique", size="sm", elem_classes="mini-btn")
                    btn_csv = gr.Button("⬇ Télécharger en CSV", size="sm", elem_classes="mini-btn")
                csv_file = gr.File(label="📄 Fichier CSV généré", interactive=False)

    popup = gr.HTML("", elem_id="popup-host")
    inputs = [age, sexe, douleur, tension, chol, glyc, ecg, fcmax, angine, oldpeak, pente]

    # Calcul : résultat + popup + historique + tableau + stats
    btn.click(show_loading, None, [out, popup], queue=False, show_progress="hidden").then(
        compute, inputs + [hist], [out, popup, hist, hist_table, hist_stats], show_progress="hidden")

    # Actions de la page Historique
    btn_clear.click(clear_history, None, [hist, hist_table, hist_stats, csv_file], show_progress="hidden")
    btn_csv.click(export_csv, [hist], [csv_file], show_progress="hidden")

    demo.load(None, None, None, js="""() => { const fmt=(d)=>{const s=d.toLocaleDateString('fr-FR',{weekday:'long',day:'numeric',month:'long',year:'numeric'});return s.charAt(0).toUpperCase()+s.slice(1)}; const tick=()=>{const n=new Date();const d=document.getElementById('clock-date');const t=document.getElementById('clock-time');if(d)d.textContent=fmt(n);if(t)t.textContent=n.toLocaleTimeString('fr-FR')}; if(window.__clockTimer)clearInterval(window.__clockTimer); tick(); window.__clockTimer=setInterval(tick,1000); }""")
demo.queue(max_size=20).launch()