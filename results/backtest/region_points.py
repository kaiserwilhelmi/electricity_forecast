"""Weather points per EIA region: principal cities of large metro areas, weighted by metro population.
Assumption (to be tested in tuning): metro assignment to regions is by the main utility serving the metro.
Population: U.S. Census Bureau, Vintage 2024 metro population estimates (cbsa-est2024-alldata.csv)."""
import sys, pandas as pd, numpy as np
P={
"CAL":[("Los Angeles-Long Beach",34.05,-118.24),("Riverside-San Bernardino",33.95,-117.40),("San Diego",32.72,-117.16),("San Francisco-Oakland",37.77,-122.42),("San Jose-Sunnyvale",37.34,-121.89),("Sacramento",38.58,-121.49),("Fresno",36.74,-119.79),("Bakersfield",35.37,-119.02),("Oxnard",34.20,-119.18),("Stockton",37.96,-121.29)],
"NW":[("Seattle",47.61,-122.33),("Portland-Vancouver",45.52,-122.68),("Denver",39.74,-104.99),("Las Vegas",36.17,-115.14),("Salt Lake City",40.76,-111.89),("Boise City",43.62,-116.20),("Spokane",47.66,-117.43),("Colorado Springs",38.83,-104.82),("Reno",39.53,-119.81),("Ogden",41.22,-111.97),("Provo",40.23,-111.66),("Billings",45.78,-108.50)],
"SW":[("Phoenix",33.45,-112.07),("Tucson",32.22,-110.97),("Albuquerque",35.08,-106.65),("El Paso",31.76,-106.49)],
"CENT":[("Kansas City",39.10,-94.58),("Oklahoma City",35.47,-97.52),("Omaha",41.26,-95.93),("Tulsa",36.15,-95.99),("Wichita, KS",37.69,-97.34),("Lincoln, NE",40.81,-96.70),("Springfield, MO",37.21,-93.29),("Fayetteville-Springdale",36.06,-94.16),("Lubbock",33.58,-101.86),("Amarillo",35.22,-101.83),("Sioux Falls",43.54,-96.73)],
"TEX":[("Dallas-Fort Worth",32.78,-96.80),("Houston",29.76,-95.37),("San Antonio",29.42,-98.49),("Austin-Round Rock",30.27,-97.74),("McAllen",26.20,-98.23),("Corpus Christi",27.80,-97.40),("Killeen",31.12,-97.73),("Midland, TX",32.00,-102.08)],
"MIDW":[("Detroit",42.33,-83.05),("Minneapolis",44.98,-93.27),("St. Louis",38.63,-90.20),("Indianapolis",39.77,-86.16),("Milwaukee",43.04,-87.91),("Louisville",38.25,-85.76),("New Orleans",29.95,-90.07),("Grand Rapids",42.96,-85.67),("Baton Rouge",30.45,-91.15),("Des Moines",41.59,-93.62),("Little Rock",34.75,-92.29),("Madison, WI",43.07,-89.40),("Jackson, MS",32.30,-90.18),("Lexington-Fayette",38.04,-84.50),("Beaumont",30.08,-94.13),("Lansing",42.73,-84.56)],
"MIDA":[("NJ part of New York metro",40.74,-74.17),("Chicago",41.88,-87.63),("Philadelphia",39.95,-75.17),("Washington-Arlington",38.91,-77.04),("Baltimore",39.29,-76.61),("Pittsburgh",40.44,-80.00),("Cincinnati",39.10,-84.51),("Cleveland, OH",41.50,-81.69),("Columbus, OH",39.96,-83.00),("Virginia Beach",36.85,-76.29),("Richmond, VA",37.54,-77.44),("Dayton",39.76,-84.19),("Allentown",40.60,-75.47),("Akron",41.08,-81.52),("Harrisburg",40.27,-76.88),("Toledo",41.65,-83.54)],
"NY":[("NY part of New York metro",40.71,-74.01),("Buffalo",42.89,-78.88),("Rochester, NY",43.16,-77.61),("Albany-Schenectady",42.65,-73.76),("Syracuse",43.05,-76.15)],
"NE":[("Boston",42.36,-71.06),("Providence",41.82,-71.41),("Hartford",41.77,-72.67),("Bridgeport",41.18,-73.19),("New Haven",41.31,-72.92),("Worcester",42.26,-71.80),("Springfield, MA",42.10,-72.59),("Portland-South Portland",43.66,-70.26),("Manchester",42.99,-71.46)],
"CAR":[("Charlotte-Concord",35.23,-80.84),("Raleigh",35.78,-78.64),("Greensboro",36.07,-79.79),("Greenville-Anderson",34.85,-82.39),("Columbia, SC",34.00,-81.03),("Charleston-North Charleston",32.78,-79.93),("Durham",35.99,-78.90),("Winston-Salem",36.10,-80.24),("Fayetteville, NC",35.05,-78.88),("Asheville",35.60,-82.55),("Myrtle Beach",33.69,-78.89)],
"SE":[("Atlanta",33.75,-84.39),("Birmingham",33.52,-86.80),("Augusta-Richmond",33.47,-81.97),("Savannah",32.08,-81.09),("Montgomery",32.37,-86.30),("Mobile",30.69,-88.04),("Columbus, GA",32.46,-84.99),("Macon",32.84,-83.63),("Gulfport",30.37,-89.09)],
"TEN":[("Nashville",36.16,-86.78),("Memphis",35.15,-90.05),("Knoxville",35.96,-83.92),("Chattanooga",35.05,-85.31),("Huntsville",34.73,-86.59)],
"FLA":[("Miami",25.76,-80.19),("Tampa",27.95,-82.46),("Orlando",28.54,-81.38),("Jacksonville, FL",30.33,-81.66),("North Port",27.34,-82.53),("Cape Coral",26.64,-81.87),("Lakeland",28.04,-81.95),("Deltona",29.21,-81.02),("Palm Bay",28.08,-80.61),("Tallahassee",30.44,-84.28),("Pensacola",30.42,-87.22),("Gainesville, FL",29.65,-82.32)],
}
c=pd.read_csv(sys.argv[1],encoding="latin-1",dtype={"CBSA":str,"STCOU":str})
metro=c[c.LSAD.str.contains("Metropolitan Statistical Area",na=False)]
ny=c[(c.CBSA=="35620")&c.STCOU.notna()]
ny_ny=ny[ny.STCOU.str.startswith("36")].POPESTIMATE2024.sum(); ny_other=ny[~ny.STCOU.str.startswith("36")].POPESTIMATE2024.sum()
g=pd.read_csv(sys.argv[2],sep="\t",dtype={"GEOID":str}); g.columns=[x.strip() for x in g.columns]; g=g.set_index("GEOID")
rows=[]
for reg,pts in P.items():
    for name,lat,lon in pts:
        if name.startswith("NY part"): rows.append((reg,name,"35620",int(ny_ny),lat,lon,np.nan)); continue
        if name.startswith("NJ part"): rows.append((reg,name,"35620",int(ny_other),lat,lon,np.nan)); continue
        m=metro[metro.NAME.str.startswith(name)] if "," in name else metro[metro.NAME.str.startswith(name)]
        if len(m)!=1: print("AMBIGUOUS/MISSING",reg,name,list(m.NAME)); continue
        r=m.iloc[0]; d=np.nan
        if r.CBSA in g.index:
            gl,go=float(g.loc[r.CBSA,"INTPTLAT"]),float(g.loc[r.CBSA,"INTPTLONG"]); d=float(np.hypot((gl-lat)*111,(go-lon)*111*np.cos(np.radians(lat))))
        rows.append((reg,r.NAME,r.CBSA,int(r.POPESTIMATE2024),lat,lon,round(d,0)))
df=pd.DataFrame(rows,columns=["region","metro","cbsa","pop2024","lat","lon","km_from_census_centroid"])
df["weight"]=df.pop2024/df.groupby("region").pop2024.transform("sum")
df.to_csv(sys.argv[3],index=False)
print(df.groupby("region").agg(points=("metro","count"),pop=("pop2024","sum")))
print("NY metro split NY/other:",ny_ny,ny_other)
print(df[df.km_from_census_centroid>70][["region","metro","km_from_census_centroid"]])
