"""
Logistic Regression
use 2020, 2021, 2022 and 2023 as training data
use 2024 test/validation data

get data together

add labels to feature on train and test

mlflow + semi-supervised -> research

plotly
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.metrics import classification_report

data = pd.read_csv('ALL_ML.csv')

b = pd.read_csv('assessments_2024.csv') #train labels

#print(pax_b[(pax_b['waterType'] == 'BEACH') & (pax_b['useGroup'] != 'RECREATION_USE')])

b = b[b['waterType'].isin(['RIVER', 'ESTUARY'])]

b = b[b["parameterGroup"].str.contains("nutrient", case=False, na=False)]

print(b['assessmentUnitId'].unique())


less_gran = b['assessmentUnitName'].unique()

for i in less_gran:
    if 'Susquehanna' in i:
        print('True')
print(data['HUC8'].unique())

all_huc8_dict = {
    "02050101": "Upper Susquehanna",
    "02050103": "Owego-Wappasening",
    "02050105": "Chemung",
    "02050106": "Upper Susquehanna-Tunkhannock",
    "02050107": "Upper Susquehanna-Lackawanna",
    "02050201": "Upper West Branch Susquehanna",
    "02050203": "Middle West Branch Susquehanna",
    "02050204": "Bald Eagle",
    "02050205": "Pine",
    "02050206": "Lower West Branch Susquehanna",
    "02050301": "Lower Susquehanna-Penns",
    "02050302": "Upper Juniata",
    "02050303": "Raystown",
    "02050304": "Lower Juniata",
    "02050305": "Lower Susquehanna-Swatara",
    "02050306": "Lower Susquehanna",
    "02060001": "Upper Chesapeake Bay",
    "02060002": "Chester-Sassafras",
    "02060003": "Gunpowder-Patapsco",
    "02060004": "Severn",
    "02060005": "Choptank",
    "02060006": "Patuxent",
    "02070001": "South Branch Potomac",
    "02070002": "North Branch Potomac",
    "02070003": "Cacapon-Town",
    "02070004": "Conococheague-Opequon",
    "02070005": "South Fork Shenandoah",
    "02070006": "North Fork Shenandoah",
    "02070007": "Shenandoah",
    "02070008": "Middle Potomac-Catoctin",
    "02070009": "Monocacy",
    "02070010": "Middle Potomac-Anacostia-Occoquan",
    "02070011": "Lower Potomac",
    "02080101": "Lower Chesapeake Bay",
    "02080102": "Great Wicomico-Piankatank",
    "02080103": "Rapidan-upper Rappahannock",
    "02080104": "Lower Rappahannock",
    "02080105": "Mattaponi",
    "02080106": "Pamunkey",
    "02080107": "York",
    "02080108": "Lynnhaven-Poquoson",
    "02080109": "Western Lower Delmarva",
    "02080110": "Eastern Lower Delmarva",
    "02080111": "Pocomoke-Western Lower Delmarva",
    "02080201": "Upper James",
    "02080202": "Maury",
    "02080203": "Middle James-Buffalo",
    "02080204": "Rivanna",
    "02080205": "Middle James-Willis",
    "02080206": "Lower James",
    "02080207": "Appomattox",
    "02080208": "Hampton Roads"
}

unit_to_huc8 = {
    # -------------------------
    # ANACOSTIA / POTOMAC AREA
    # -------------------------
    "MD-ANATF": "02070010",   # Anacostia River → Middle Potomac–Anacostia–Occoquan
    "MD-POTTF": "02070008",   # Upper Potomac TF → Middle Potomac–Catoctin
    "MD-POTMH": "02070011",   # Lower Potomac Mesohaline → Lower Potomac
    "MD-POTOH1": "02070011",  # Lower Potomac OH
    "MD-POTOH2": "02070011",  # Port Tobacco Creek → Lower Potomac
    "MD-POTOH3": "02070011",  # Nanjemoy Creek → Lower Potomac
    "MD-PISTF": "02070010",   # Piscataway Creek → Anacostia/Occoquan (HUC8 02070010)

    # -------------------------
    # GUNPOWDER / PATAPSCO / BACK / BUSH RIVER
    # -------------------------
    "MD-GUNOH": "02060003",   # Gunpowder River
    "MD-PATMH": "02060003",   # Patapsco River mesohaline
    "MD-BACOH": "02060003",   # Back River OH
    "MD-BSHOH": "02060003",   # Bush River OH
    "MD-MIDOH": "02060003",   # Middle River OH
    "MD-SEVMH": "02060004",   # Severn River
    "MD-MAGMH": "02060003",   # Magothy River
    "MD-SOUMH": "02060004",   # South River
    "MD-WSTMH": "02060004",   # West River

    # -------------------------
    # CHESTER / CHOPTANK / EASTERN SHORE
    # -------------------------
    "MD-CHSTF": "02060002",
    "MD-CHSOH": "02060002",
    "MD-CHSMH": "02060002",   # Chester River system
    "MD-CHOTF": "02060005",   # Upper Choptank → Choptank HUC8
    "MD-CHOOH": "02060005",
    "MD-CHOMH1": "02060005",
    "MD-CHOMH2": "02060005",

    "MD-EASMH": "02060005",   # Eastern Bay
    "MD-LCHMH": "02060005",   # Little Choptank
    "MD-BIGMH": "02080111",   # Big Annemessex → Pocomoke/Delmarva
    "MD-MANMH": "02080111",   # Manokin River
    "MD-FSBMH": "02080111",   # Fishing Bay
    "MD-POCMH": "02080111",   # Pocomoke Mesohaline
    "MD-POCOH": "02080111",   # Pocomoke Oligohaline
    "MD-NANTF": "02080110",   # Upper Nanticoke
    "MD-NANOH": "02080110",
    "MD-NANMH": "02080110",

    # -------------------------
    # NORTHERN BAY TRIBUTARIES
    # -------------------------
    "MD-ELKOH": "02060002",   # Elk River
    "MD-NORTF": "02060002",   # North East River TF
    "MD-BOHOH": "02060002",   # Bohemia River
    "MD-SASOH": "02060002",   # Sassafras River

    # -------------------------
    # MAINSTEM CHESAPEAKE BAY (dominant HUC8 per CBP polygons)
    # -------------------------
    "MD-CB1TF": "02080101",   # Northern Bay TF → Lower Chesapeake Bay
    "MD-CB2OH": "02080101",
    "MD-CB3MH": "02080101",
    "MD-CB4MH": "02080101",
    "MD-CB5MH": "02080101",

    # -------------------------
    # PATUXENT
    # -------------------------
    "MD-PAXTF": "02060006",
    "MD-PAXOH": "02060006",
    "MD-PAXMH": "02060006",
    "MD-WBRTF": "02060006",   # Western Branch Patuxent

    # -------------------------
    # TANGIER SOUND / LOWER SHORE
    # -------------------------
    "MD-TANMH": "02080111",
    "MD-HNGMH": "02080111",
    "MD-WICMH": "02080111",

    # -------------------------
    # RHODE / OTHER MID-BAY TRIBUTARIES
    # -------------------------
    "MD-RHDMH": "02060004",   # Rhode River

    # -------------------------
    # NON-TIDAL STREAM IDs (NHD-based)
    # These map cleanly via leading HUC12 → HUC8
    # -------------------------
    "MD-02130802": "02130802"[:8],  # → 021308
    "MD-02130805": "02130805"[:8],
    "MD-02130904": "02130904"[:8],
    "MD-02130906": "02130906"[:8],
    "MD-02131104": "02131104"[:8],
    "MD-02140205": "02140205"[:8],
    "MD-02140207": "02140207"[:8],
    "MD-02140502": "02140502"[:8],
    "MD-02140504": "02140504"[:8],
    "MD-02141002": "02141002"[:8],
    "MD-02141003": "02141003"[:8],
    "MD-02141004": "02141004"[:8],
    "MD-05020203": "05020203"[:8],

    # -------------------------
    # NON-TIDAL WITH NAMES (UTs, Creeks)
    # All get HUC8 = first 8 digits of the embedded HUC12
    # -------------------------
    "MD-02130104-T": "02130104"[:8],
    "MD-02130106-T": "02130106"[:8],
    "MD-021309061016-Deep_Run": "02130906"[:8],
    "MD-021309041034-Jones_Falls7": "02130904"[:8],
    "MD-02130308-Transquaking_River": "02130308"[:8],
    "MD-021303050581-Rewastico_Creek": "02130305"[:8],
    "MD-021310040986-Bear_Neck_Creek": "02131004"[:8],
    "MD-021303050581-UT_Rewastico_Creek_1": "02130305"[:8],
    "MD-021303080592-Transquaking_River_1": "02130308"[:8],
    "MD-021303080600-Transquaking_River_2": "02130308"[:8],
    "MD-021303060609-UT_Marshyhope_Creek_2": "02130306"[:8],
    "MD-021303080596-Chicamacomico_River_2": "02130308"[:8],
    "MD-021303080599-Chicamacomico_River_1": "02130308"[:8],
    "MD-021303070552-Little_Maple_Dam_Branch": "02130307"[:8],
    "MD-021303070552-Little_Blackwater_River_1": "02130307"[:8],
    "MD-021303070552-Little_Maple_Dam_Branch_1": "02130307"[:8],
}



c = pd.read_csv('assessments_2022.csv')
d = pd.read_csv('assessments_2018.csv')
e = pd.read_csv('assessments_2016.csv')

"""

b = b[b["assessmentUnitName"].str.contains("patuxent", case=False, na=False)]

c = c[c["assessmentUnitName"].str.contains("patuxent", case=False, na=False)]
d = d[d["assessmentUnitName"].str.contains("patuxent", case=False, na=False)]
e = e[e["assessmentUnitName"].str.contains("patuxent", case=False, na=False)]


for key, value in unit_to_huc8.items():
    if b['assessmentUnitId'] == key:
        b['HUC8'] = value
    if c['assessmentUnitId'] == key:
        c['HUC8'] = value
    if d['assessmentUnitId'] == key:
        d['HUC8'] = value
    if e['assessmentUnitId'] == key:
        e['HUC8'] = value
"""

b['HUC8'] = b['assessmentUnitId'].map(unit_to_huc8)
c['HUC8'] = c['assessmentUnitId'].map(unit_to_huc8)
d['HUC8'] = d['assessmentUnitId'].map(unit_to_huc8)
e['HUC8'] = e['assessmentUnitId'].map(unit_to_huc8)

b = b[b["parameterGroup"].str.contains("nutrient", case=False, na=False)]

c = c[c["parameterGroup"].str.contains("nutrient", case=False, na=False)]
d = d[d["parameterGroup"].str.contains("nutrient", case=False, na=False)]
e = e[e["parameterGroup"].str.contains("nutrient", case=False, na=False)]

b['parameterAttainment'] = (b['parameterAttainment'] == "Not meeting criteria").astype(int)

c['parameterAttainment'] = (c['parameterAttainment'] == "Not meeting criteria").astype(int)
d['parameterAttainment'] = (d['parameterAttainment'] == "Not meeting criteria").astype(int)
e['parameterAttainment'] = (e['parameterAttainment'] == "Not meeting criteria").astype(int)


labels_2024 = (
    b.groupby("HUC8")["parameterAttainment"]
      .min()
      .reset_index()
      
)

labels_2024['Year'] = 2024

labels_2022 = (
    c.groupby("HUC8")["parameterAttainment"]
      .min()
      .reset_index()
      
)

labels_2022['Year'] = 2022

labels_2018 = (
    d.groupby("HUC8")["parameterAttainment"]
      .min()
      .reset_index()
      
)

labels_2018['Year'] = 2018

labels_2016 = (
    e.groupby("HUC8")["parameterAttainment"]
      .min()
      .reset_index()
      
)

labels_2016['Year'] = 2016


year_labels = pd.concat([labels_2016, labels_2018, labels_2022, labels_2024], ignore_index=True)


train = data[data['SampleDate'].str.contains('2016|2017|2018|2019|2020|2021|2022|2023', case=False, na=False )]

test = data[data['SampleDate'].str.contains('2024', case=False, na=False)]

train['SampleDate'] = pd.to_datetime(train['SampleDate'])
train['Year'] = train['SampleDate'].dt.year

nitrogen = train[train['Parameter'].str.contains('TDN', case=False, na=False)]
phosphourous = train[train['Parameter'].str.contains('TDP', case=False, na=False)]
tn = train[train['Parameter'].str.contains('TN', case=False, na=False)]
tp = train[train['Parameter'].str.contains('TP', case=False, na=False)]

                                   

avg_tdn = nitrogen.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TDN'})
avg_tdp = phosphourous.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TDP'})
avg_tn = tn.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TN'})
avg_tp = tp.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TP'})



values1 = pd.merge(avg_tdn, avg_tdp, on=['HUC8', 'Year'], how='outer').sort_values(['HUC8', 'Year'])
values2 = pd.merge(avg_tn, avg_tp, on=['HUC8', 'Year'], how='outer').sort_values(['HUC8', 'Year'])

values = pd.merge(values1, values2, on=['HUC8', 'Year'], how='outer').sort_values(['HUC8', 'Year'])


test['SampleDate'] = pd.to_datetime(test['SampleDate'])
test['Year'] = test['SampleDate'].dt.year

nitrogen_test = test[test['Parameter'].str.contains('TDN', case=False, na=False)]
phosphourous_test = test[test['Parameter'].str.contains('TDP', case=False, na=False)]
tn_test = test[test['Parameter'].str.contains('TN', case=False, na=False)]
tp_test = test[test['Parameter'].str.contains('TP', case=False, na=False)]
                                           

avg_tdn_test = nitrogen_test.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TDN'})
avg_tdp_test = phosphourous_test.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TDP'})
avg_tn_test = tn_test.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TN'})
avg_tp_test = tp_test.groupby(['HUC8', 'Year'], as_index=False)['MeasureValue'].mean().rename(columns={'MeasureValue': 'TP'})



values1_test = pd.merge(avg_tdn_test, avg_tdp_test, on=['HUC8', 'Year'], how='outer').sort_values(['HUC8', 'Year'])
values2_test = pd.merge(avg_tn_test, avg_tp_test, on=['HUC8', 'Year'], how='outer').sort_values(['HUC8', 'Year'])

test_2024 = pd.merge(values1_test, values2_test, on=['HUC8', 'Year'], how='outer').sort_values(['HUC8', 'Year'])


#combining features and labels

values["HUC8"] = values["HUC8"].astype(str).str.zfill(8)
year_labels["HUC8"] = year_labels["HUC8"].astype(str).str.zfill(8)
values = values.set_index(['HUC8','Year'])
year_labels = year_labels.set_index(['HUC8','Year'])

# final_train = values.merge(year_labels, on=["HUC8", "Year"], how="")
final_train = values.reset_index()

final_train = final_train.merge(
    year_labels,
    on=["HUC8", "Year"],
    how="left"
)
final_train = final_train.set_index(["HUC8", "Year"])

final_train = (
    final_train
    .groupby(level="HUC8", group_keys=False)
    .filter(lambda x: x["parameterAttainment"].notna().any())
)
# pdb.set_trace()
test_2024["HUC8"] = test_2024["HUC8"].astype(str).str.zfill(8)
test_2024 = test_2024.merge(
    year_labels,
    on=["HUC8", "Year"],
    how="left"
)

test_2024 = test_2024.set_index(["HUC8", "Year"])
test_2024 = (
    test_2024
    .groupby(level="HUC8", group_keys=False)
    .filter(lambda x: x["parameterAttainment"].notna().any())
)


#final train done


X = final_train[['TDN', 'TDP', 'TN', 'TP']].copy()
y = final_train['parameterAttainment'].copy()
X_test = test_2024[['TDN', 'TDP', 'TN', 'TP']]

y = y.fillna(-1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(X_test)

model = LabelSpreading(kernel='rbf', gamma=0.25, alpha=0.2, max_iter=50)
model.fit(X_scaled, y)

y_pred = model.transduction_

final_train['Predicted_Label'] = y_pred


y_pred_test = model.predict(X_test_scaled)
y_prob_test = model.predict_proba(X_test_scaled)

test_2024['Predicted_Label'] = y_pred_test
test_2024['Prob_NotMeeting'] = y_prob_test[:, 1] if y_prob_test.shape[1] > 1 else np.nan

test_2024 = test_2024.reset_index()
test_2024['Region'] = test_2024['HUC8'].map(all_huc8_dict)

print(final_train)
print(test_2024)



