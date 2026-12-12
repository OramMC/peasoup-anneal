"""Diagnostic only. Compare nominal legacy site and MeerKAT at the observation epochs."""
from pathlib import Path
import csv
import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.time import Time
from astropy.utils import iers
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools'))
from ter5_frequency_mask import catalog_rows
iers.conf.auto_download=False
p=Path(__file__).resolve().parents[1]
cat=list(catalog_rows(p/'inputs/pulsar_list_Ter5.xlsx'))
sky=SkyCoord([t[1] for t in cat],[t[2] for t in cat],unit=(u.hourangle,u.deg))
freq=np.array([t[4] for t in cat])
# Approximate core for site comparison. A kilometre in altitude is immaterial here.
loc=EarthLocation.from_geodetic((21+26/60+33.62/3600)*u.deg,-(30+42/60+48.55/3600)*u.deg,1*u.km)
data=[]
for row in csv.DictReader(open(p/'inputs/observations.tsv'),delimiter='\t'):
    d=p/'inputs'/row['id']
    times=Time(float(row['mjd']),format='mjd',scale='utc')+np.arange(3)*float(row['seconds'])*u.s/2
    center=np.array([freq*(1+sky.radial_velocity_correction(obstime=t,location=loc).to_value(u.m/u.s)/299792458.) for t in times])
    orig=list(csv.DictReader(open(d/'v1.csv')))
    for i,r in enumerate(orig):
        assert r['name']==cat[i][0]
        w=float(r['half_width_hz'])
        df=center[1,i]-float(r['center_hz'])
        data.append(dict(obs=row['id'],name=r['name'],v1_hz=r['center_hz'],meerkat_hz=center[1,i],
                         delta_hz=df,meerkat_drift_hz=max(abs(center[:,i]-center[1,i])),width_hz=w,abs_delta_over_width=abs(df)/w))
with (p/'reports/sites.csv').open('w') as f:
    a=csv.DictWriter(f,fieldnames=data[0]); a.writeheader();a.writerows(data)
print(max(abs(d['delta_hz']) for d in data),max(d['abs_delta_over_width'] for d in data))
print([d for d in data if d['name'].endswith('2446I') and d['obs'] in ('I13','N21')])
