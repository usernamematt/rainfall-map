"""Save Environment Canada 24-hour radar rain totals as small data images.

Runs in GitHub Actions. For each radar and each day still on the MSC Datamart
(about the last 30 days), it downloads the 24-hour accumulation GIF valid at
12:00 UTC, turns each pixel's colour back into a rain class, and writes
data/radar/<RADAR>/<YYYYMMDD>.png (one byte per km: 0 = under 0.5 mm,
1-14 = the colour classes, 255 = unknown). data/radar/index.json lists what
exists. The web app adds these up over any dates.
"""
import io, json, os, sys, time, datetime as dt
import urllib.request
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'radar')
DAYS_BACK = int(os.environ.get('DAYS_BACK', '30'))
# radars to save; western Canada by default (add IDs from RADARS below to cover more)
SAVE = os.environ.get('RADAR_IDS', 'CASAG,CASHP,CASSS,CASPG,CASSR,CASFM,CASCV,CASCL,CASSM,CASSU,CASRA,CASBE,CASFW,CASWL').split(',')
BASE = 'https://dd.weather.gc.ca/{day}/WXO-DD/radar/24_HR_ACCUM/GIF/{rid}/{day}T{hm}Z_MSC_Radar-DPQPE_{rid}_Accum24h.gif'
TIMES = ['1200', '1206', '1154', '1212', '1148']

# id: (name, lat, lon)
RADARS = {
 'CASAG': ('Aldergrove', 49.01662, -122.48698), 'CASBE': ('Bethune', 50.57118, -105.18290),
 'CASBV': ('Blainville', 45.70634, -73.85852), 'CASBI': ('Britt', 45.79317, -80.53385),
 'CASCV': ('Carvel', 53.56056, -114.14495), 'CASCM': ('Chipman', 46.22232, -65.69924),
 'CASCL': ('Cold Lake', 54.3785, -110.061378), 'CASDR': ('Dryden', 49.85823, -92.79698),
 'CASTS': ('Egbert', 44.2305662, -79.7803300), 'CASET': ('Exeter', 43.37243, -81.38070),
 'CASFM': ('Fort McMurray', 56.375642, -111.215177), 'CASFW': ('Foxwarren', 50.54887, -101.08570),
 'CASFT': ('Franktown', 45.04101, -76.11617), 'CASGO': ('Gore', 45.09850, -63.70433),
 'CASHP': ('Halfmoon Peak', 49.527017, -123.853583), 'CASHR': ('Holyrood', 47.32644, -53.12658),
 'CASKR': ('King City', 43.96393, -79.57388), 'CASLA': ('Landrienne', 48.55136, -77.80809),
 'CASMM': ('Marble Mountain', 48.93028, -57.83417), 'CASMB': ('Marion Bridge', 45.94972, -60.20521),
 'CASMA': ('Mont Apica', 47.977908, -71.430833), 'CASMR': ('Montreal River', 47.24773, -84.59652),
 'CASSS': ('Silver Star', 50.36950, -119.06436), 'CASPG': ('Prince George', 53.61308, -122.95441),
 'CASRA': ('Radisson', 52.52048, -107.44269), 'CASSF': ('Sainte-Francoise', 46.449556, -71.913831),
 'CASSU': ('Schuler', 50.31250, -110.19556), 'CASRF': ('Smooth Rock Falls', 49.28146, -81.79406),
 'CASSR': ('Spirit River', 55.69494, -119.23043), 'CASSM': ('Strathmore', 51.20613, -113.39937),
 'CASSN': ('Superior West', 48.595876, -89.100129), 'CASVD': ("Val d'Irene", 48.48028, -67.60111),
 'CASWL': ('Woodlands', 50.15389, -97.77833),
}

# legend colours, lowest class first (mm range in CLASSES)
COLOURS = [(153, 204, 255), (0, 153, 255), (0, 255, 102), (0, 204, 0), (0, 153, 0), (0, 102, 0),
           (255, 255, 51), (255, 204, 0), (255, 153, 0), (255, 102, 0), (255, 0, 0), (255, 0, 153),
           (153, 51, 204), (102, 0, 153)]
CLASSES = [[0.5, 1], [1, 2], [2, 4], [4, 8], [8, 12], [12, 16], [16, 24], [24, 32], [32, 50],
           [50, 64], [64, 100], [100, 125], [125, 200], [200, 250]]
DRY = [(153, 153, 102), (51, 51, 102)]  # land and lake background: under 0.5 mm
CX, CY, R = 240, 239, 236  # radar centre pixel and usable radius (1 km per pixel)


def decode(gif_bytes):
    im = Image.open(io.BytesIO(gif_bytes)).convert('RGB')
    a = np.asarray(im)[:480, :480].astype(np.int32)
    key = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    out = np.full(key.shape, 255, np.uint8)
    for c in DRY:
        out[key == ((c[0] << 16) | (c[1] << 8) | c[2])] = 0
    for i, c in enumerate(COLOURS):
        out[key == ((c[0] << 16) | (c[1] << 8) | c[2])] = i + 1
    yy, xx = np.mgrid[0:480, 0:480]
    inside = (xx - CX) ** 2 + (yy - CY) ** 2 <= R * R
    out[~inside] = 255
    # fill range rings, town names and markers from neighbouring pixels
    for _ in range(10):
        gap = (out == 255) & inside
        if not gap.any():
            break
        best = np.full(out.shape, 255, np.uint8)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            sh = np.roll(np.roll(out, dy, 0), dx, 1)
            take = (best == 255) & (sh != 255)
            best[take] = sh[take]
        out[gap] = best[gap]
    return out


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'rainfall-map (github actions)'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def main():
    os.makedirs(OUT, exist_ok=True)
    idx_path = os.path.join(OUT, 'index.json')
    index = {}
    today = dt.datetime.now(dt.timezone.utc)
    new = 0
    for rid in SAVE:
        name, lat, lon = RADARS[rid]
        folder = os.path.join(OUT, rid)
        os.makedirs(folder, exist_ok=True)
        have = set(f[:8] for f in os.listdir(folder) if f.endswith('.png'))
        for k in range(DAYS_BACK + 1):
            d = (today - dt.timedelta(days=k))
            day = d.strftime('%Y%m%d')
            if day in have:
                continue
            if k == 0 and today.hour < 13:
                continue  # today's 12 UTC file isn't out yet
            for hm in TIMES:
                try:
                    data = fetch(BASE.format(day=day, rid=rid, hm=hm))
                except Exception:
                    continue
                try:
                    grid = decode(data)
                except Exception as e:
                    print('decode failed', rid, day, e)
                    break
                Image.fromarray(grid, 'L').save(os.path.join(folder, day + '.png'), optimize=True)
                have.add(day)
                new += 1
                print('saved', rid, day, hm)
                break
            time.sleep(0.05)
        index[rid] = {'name': name, 'lat': lat, 'lon': lon, 'days': sorted(have)}
    meta = {'updated': today.strftime('%Y-%m-%dT%H:%MZ'), 'valid_hour_utc': 12, 'km_per_pixel': 1,
            'centre_px': [CX, CY], 'radius_px': R, 'classes_mm': CLASSES, 'radars': index}
    json.dump(meta, open(idx_path + '.tmp', 'w'), separators=(',', ':'))
    os.replace(idx_path + '.tmp', idx_path)
    print('new files:', new)


if __name__ == '__main__':
    main()
