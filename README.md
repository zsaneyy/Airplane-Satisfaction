# ✈️ Légitársasági utaselégedettség előrejelzése & Interaktív ML App

A projekt célja nem csupán egy pontos osztályozó modell betanítása volt, hanem a döntések SHAP magyarázhatósága, az üzleti korlátok feltárása, valamint mindezek bemutatása egy élő, interaktív Streamlit webalkalmazásban.
---

## 🎯 A projekt célja és főbb elemei

* **Elégedettség előrejelzése:** Logisztikus Regresszió (alapmodell) és Döntési Fa (`DecisionTreeClassifier`) összehasonlítása az utasok elégedettségének (`satisfied` vs. `neutral or dissatisfied`) előrejelzésére.
* **Modellstabilitás és felelős kiértékelés:** 5-szörös rétegzett keresztvalidáció (*Stratified K-Fold CV*), valamint szegmensenkénti **F1-score** és tévesztési mátrixok vizsgálata az osztály-egyensúlytalanság feltárására.
* **Magyarázhatóság (SHAP):** Globális (*Beeswarm*) és lokális (*Waterfall*) SHAP-elemzés a modell döntéseinek transzparenssé tételére.
* **Üzleti kiegészítő elemzések:** Az utashűség (*Customer Loyalty*) mozgatórugóinak és az érkezési késések lélektani tűréshatárának vizsgálata.
* **Interaktív webalkalmazás (`app.py`):** Valós idejű predikció és élő SHAP-magyarázat egy böngészőből használható Streamlit felületen.

---

## 📊 Főbb eredmények és metrikák

### 1. Modellek összehasonlítása
A hiányzó érkezési késések pótlása (mediánnal, kizárólag a tanítóhalmazon számolva az adatszivárgás elkerülésére) és a változók standardizálása után a modellek az alábbi eredményeket érték el:

| Modell | 5-Fold CV Accuracy | 5-Fold CV F1-score | Teszthalmaz Accuracy |
| :--- | :---: | :---: | :---: |
| **Logisztikus Regresszió** | 87,48% (±0,25%) | 0,8526 (±0,0029) | 87,13% |
| **Döntési Fa (`max_depth=6`)** | **92,00% (±0,19%)** | **0,9091 (±0,0022)** | **91,96%** |

### 2. Szegmensenkénti elemzés – Az „Accuracy-csapda”
Bár a Döntési Fa minden utasszegmensben 90% feletti pontosságot (*Accuracy*) ért el, az **F1-score** feltárta az osztály-egyensúlytalanság hatását:
* **Personal Travel (Személyes út):** 94,63% Accuracy, de mindössze **0,690 F1-score**. Mivel a személyes utazók ~90%-a elégedetlen, a modell a kisebbségi (elégedett) csoport közel 40%-át nem ismeri fel.
* **Business osztály:** 91,47% Accuracy mellett **0,941 F1-score** – a modell ebben a szegmensben a legmegbízhatóbb.
* **Üzleti kockázat (Tévesztési mátrix):** A teszthalmazon **1 229 False Positive** (valójában elégedetlen, de elégedettnek jósolt) és **859 False Negative** eset fordult elő. Üzleti szempontból a False Positive hibák a veszélyesebbek, mert ezek az elégedetlen utasok rejtve maradnak a rendszer előtt.

### 3. Modell magyarázhatósága (SHAP)
* **Globális hatás (Beeswarm):** A két legerősebb döntési tényező az **Online boarding** és az **Inflight wifi service**, amelyeket az utazás célja (*Type of Travel*) és az osztály (*Class*) követ. A modell azt is sikeresen megtanulta, hogy a Wi-Fi esetében a `0`-s érték (*Nem értelmezhető / N/A*) nem rossz értékelést jelent.
* **Lokális elemzés (Waterfall):** Egy konkrét *False Negative* utas elemzése megmutatta, hogyan húzta le a gyenge *Online boarding* (`-0,26`) és *Wi-Fi* (`-0,07`) értékelés a jósolt elégedettségi valószínűséget 7,5%-ra a valós elégedettség ellenére.

### 4. Üzleti kiegészítő kutatások
* **Mi teszi a hűséges utast?** A változófontosság alapján a hűséget nem elsősorban az adott járaton szerzett elégedettség, hanem az utas profilja és kontextusa határozza meg: **Utazás célja, Életkor és Repülési távolság**.
* **Hol van a késések tűréshatára?** Nem lineáris összefüggés rajzolódott ki: a lélektani határ már **15 percnél** húzódik (az elégedettség 45,6%-ról 35,3%-ra zuhan a 16–30 perces sávban). 30 perc felett azonban „plató” alakul ki (120+ percnél is 36,6%), ami az adathalmazból hiányzó kompenzációs tényezőkre (pl. voucherek, ingyen étkezés) utalhat.

---

## 🖥️ Interaktív alkalmazás (Streamlit)

Az `app.py` betölti a notebookban betanított és lementett modellt (`models/tree_model.joblib`) és skálázót (`models/scaler.joblib`), majd lehetővé teszi:
* Az utas profiljának és a 14 szolgáltatás értékelésének interaktív beállítását.
* Az elégedettség és annak valószínűségének valós idejű előrejelzését.
* **Élő SHAP Waterfall ábra** generálását az adott utas döntésének indoklásához.

### A "mintautas"
![img.png](img.png)
![img_1.png](img_1.png)

### A "csalódott Business utas"
![img_2.png](img_2.png)
![img_3.png](img_3.png)

### A "Személyes út" teszt
![img_4.png](img_4.png)
![img_5.png](img_5.png)

---

## 📂 Projekt struktúra

```text
airplane_satisfaction_ds/
├── data/
│   ├── train.csv                 # Tanító adathalmaz (Kaggle)
│   └── test.csv                  # Teszt adathalmaz (Kaggle)
├── models/
│   ├── tree_model.joblib         # Betanított DecisionTreeClassifier modell
│   └── scaler.joblib             # Tanítóhalmazra illesztett StandardScaler
├── notebook/
│   └── analysis.ipynb            # Teljes EDA, modellezés, CV, SHAP és üzleti elemzések
├── app.py                        # Interaktív Streamlit webalkalmazás
├── requirements.txt              # Szükséges Python csomagok
└── README.md                     # Projekt dokumentáció
```

---

## 🚀 Telepítés és futtatás lokálisan

1. **Repó klónozása:**
   ```bash
   git clone https://github.com/<felhasznaloneved>/<repo-neve>.git
   cd <repo-neve>
   ```

2. **Függőségek telepítése:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Megjegyzés: a `shap` és a `numba` kompatibilitása érdekében a `requirements.txt` a `numpy<2.5` verziót használja.)*

3. **Interaktív alkalmazás indítása:**
   ```bash
   streamlit run app.py
   ```

4. **Notebook megnyitása (opcionális):**
   ```bash
   jupyter notebook notebook/analysis.ipynb
   ```

---

## 💻 Használt technológiák

* **Python 3**
* **Pandas & NumPy** – adatelőkészítés és elemzés
* **Scikit-learn** – modellezés, `StandardScaler`, `StratifiedKFold`, metrikák
* **SHAP** – globális és lokális modellmagyarázat
* **Matplotlib & Seaborn** – adatvizualizáció
* **Streamlit & Joblib** – interaktív webes felület és modell-szerializáció

---

## 📄 Adatforrás

Az elemzés a Kaggle-ön publikált [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) adathalmazon alapul.