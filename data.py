import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors

flow = pd.read_csv('Patuxent_HU8_Shape/Shape/NHDFlowline.dbf')

print(flow.head())

df = pd.read_csv("Points_of_Interest.csv")

df["SampleDate"] = pd.to_datetime(df["SampleDate"], errors="coerce")
df = df[df["SampleDate"].dt.year == 2024]

url = "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"
world = gpd.read_file(url)

pax = gpd.read_file("Patuxent_HU8_Shape/Shape/WBDHU8.shp")
pax_f = gpd.read_file("Patuxent_HU8_Shape/Shape/NHDFlowline.shp")

upper_chesapeake = gpd.read_file("Upper_Chesapeake_HU8_Shape/Shape/WBDHU8.shp")
pot_catocin = gpd.read_file("Potomac_Catocin_HU8_Shape/Shape/WBDHU8.shp")
pot_anacostia = gpd.read_file("Potomac_Anacostia_HU8_Shape/Shape/WBDHU8.shp")
low_pot = gpd.read_file("Lower_Potomac_HU8_Shape/Shape/WBDHU8.shp")
low_ches = gpd.read_file("Lower_Chesapeake_HU8_Shape/Shape/WBDHU8.shp")
sev = gpd.read_file("Severn_River_HU8_Shape/Shape/WBDHU8.shp")
west_delma = gpd.read_file("West_Delmarva_HU8_Shape/Shape/WBDHU8.shp")
east_delma = gpd.read_file("East_Delmarva_HU8_Shape/Shape/WBDHU8.shp")
chop = gpd.read_file("Choptank_HU8_Shape/Shape/WBDHU8.shp")
lsus = gpd.read_file("Lower_Susquehanna_HU8_Shape/Shape/WBDHU8.shp")
chester = gpd.read_file("Chester_Sassafras_HU8_Shape/Shape/WBDHU8.shp")
gunpowder = gpd.read_file("Gunpowder_Patapsco_HU8_Shape/Shape/WBDHU8.shp")
monocacy = gpd.read_file("Monocacy_HU8_Shape/Shape/WBDHU8.shp")
lrap = gpd.read_file("Lower_Rappahannock_HU8_Shape/Shape/WBDHU8.shp")
urap = gpd.read_file("Upper_Rappahannock_HU8_Shape/Shape/WBDHU8.shp")


geometry = [Point(xy) for xy in zip(df.Longitude, df.Latitude)]
gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
nitrogen_gdf = gdf[gdf["Parameter"].str.contains("TDN", case=False, na=False)]
chlor_gdf = gdf[gdf["Parameter"].str.contains("CHLA", case=False, na=False)]

world = world.to_crs(epsg=3857)
pax = pax.to_crs(epsg=3857)
pax_f = pax_f.to_crs(epsg=3857)

upper_chesapeake = upper_chesapeake.to_crs(epsg=3857)
pot_catocin = pot_catocin.to_crs(epsg=3857)
pot_anacostia = pot_anacostia.to_crs(epsg=3857)
low_pot = low_pot.to_crs(epsg=3857)
low_ches = low_ches.to_crs(epsg=3857)
sev = sev.to_crs(epsg=3857)
west_delma = west_delma.to_crs(epsg=3857) 
east_delma = east_delma.to_crs(epsg=3857) 
chop = chop.to_crs(epsg=3857)
lsus = lsus.to_crs(epsg=3857)
chester = chester.to_crs(epsg=3857)
gunpowder = gunpowder.to_crs(epsg=3857)
monocacy = monocacy.to_crs(epsg=3857)
lrap = lrap.to_crs(epsg=3857)
urap = urap.to_crs(epsg=3857)



nitrogen_gdf = nitrogen_gdf.to_crs(epsg=3857)
chlor_gdf = chlor_gdf.to_crs(epsg=3857)
fig, ax = plt.subplots(figsize=(8, 8))

#world.plot(ax=ax, color="lightgray", edgecolor="white", linewidth=1.5, label="Mid-Atlantic")

watersheds = {
    "Patuxent River": pax,
    "Upper Chesapeake": upper_chesapeake,
    "Potomac Catocin": pot_catocin,
    "Potomac Anacostia": pot_anacostia,
    "Lower Potomac": low_pot,
    "Lower Chesapeake": low_ches,
    "Severn River": sev,
    "Western Delmarva": west_delma,
    "Eastern Delmarva": east_delma,
    "Choptank": chop,
    "Lower Susquehanna": lsus,
    "Chester-Sassafras": chester,
    "Gunpowder-Patapsco": gunpowder,
    "Monocacy": monocacy,
    "Upper Rappahannock": urap,
    "Lower Rappahannock": lrap,
    
}

colors = plt.cm.tab20.colors  



handles = []
for (label, gdf), color in zip(watersheds.items(), colors):
    gdf.plot(ax=ax, color=color, edgecolor="black", linewidth=1.5)
    handles.append(mpatches.Patch(color=color, label=label))



#pax_f.plot(ax=ax, color="red", linewidth=0.7, alpha=0.5, zorder=1)

ax.legend(
    handles=handles,
    title="Watersheds",
    fontsize=7,
    title_fontsize=8,
    loc="center right",       
    bbox_to_anchor=(0.25, 0.5),  
    frameon=True
)
plt.tight_layout()

nitrogen_gdf.plot(
    ax=ax,
    column="MeasureValue",
    cmap="OrRd",
    legend=True,
    markersize=30,
    alpha=0.7,
    edgecolor="k"
)

chlor_gdf.plot(
    ax=ax,
    column="MeasureValue",
    cmap="YlGn",
    legend=True,
    markersize=30,
    alpha=0.7,
    edgecolor="k"
)


#ax.set_xlim(-8900000, -7800000)
#ax.set_ylim(4450000, 5150000)
ax.set_xlim(-8900000, -8300000)  
ax.set_ylim(4450000, 4950000)    

ax.set_title("Chesapeake Total Disolved Nitrogen", fontsize=14)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")


plt.show()

"""
# Plot
fig, ax = plt.subplots(figsize=(8, 8))
world.plot(ax=ax, color="lightgray", edgecolor="white")
gdf.plot(ax=ax, color="red", markersize=50)

# Focus on Mid-Atlantic region
ax.set_xlim(-80, -70)
ax.set_ylim(37, 43)
plt.title("Mid-Atlantic US")
plt.show()
"""

#replace gray stuff with shape file
#correlation on nitrogen and phospherous
#farm data?
#spacial auto correlation

#flowlines -> what are they?
#progress bar of flowlines
#what is the relatioship between flowlines and nitrogen, does it decrease linearly?
#look at other nutrients also heavy metals -> do they correlate?