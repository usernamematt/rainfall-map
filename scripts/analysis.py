"""Save Environment Canada's 2.5 km precipitation analysis (HRDPA) one day at a time.

GeoMet only keeps the 2.5 km analysis for about 30 days. This runs in GitHub
Actions and keeps a copy of each 24-hour total (ending 12:00 UTC) for western
Canada, so the app can use 2.5 km data for any date after this started.

Each day is data/analysis/<YYYYMMDD>.png, one byte per grid square:
  0-199   = value / 10 mm         (0.0 to 19.9 mm, 0.1 mm steps)
  200-254 = 20 + (value-200) * 2 mm (20 to 128 mm, 2 mm steps)
  255     = no data
data/analysis/index.json gives the grid's bounding box and size.
"""
import io, json, os, time, datetime as dt
import urllib.request
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'analysis')
DAYS_BACK = int(os.environ.get('ANALYSIS_DAYS_BACK', '29'))
BBOX = [-139.1, 48.9, -88.9, 60.0]  # west, south, east, north (western Canada)
LAYER = 'HRDPA_2.5km_Precip-Accum24h-T12Z'
URL = ('https://geo.weather.gc.ca/geomet?service=WCS&version=2.0.1&request=GetCoverage'
       '&coverageid={layer}&subsettingcrs=EPSG:4326&outputcrs=EPSG:4326'
       '&subset=lat({s},{n})&subset=long({w},{e})&format=image/tiff&time={t}')


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'rainfall-map (github actions)'})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()


def read_tiff(data):
    im = Image.open(io.BytesIO(data))
    a = np.asarray(im, dtype=np.float32)
    tie = im.tag_v2.get(33922)    # ModelTiepoint: i, j, k, x, y, z
    scale = im.tag_v2.get(33550)  # ModelPixelScale: sx, sy, sz
    h, w = a.shape
    x0, y0 = tie[3], tie[4]
    bbox = [x0, y0 - h * scale[1], x0 + w * scale[0], y0]
    return a, [round(v, 5) for v in bbox]


def encode(mm):
    out = np.full(mm.shape, 255, np.uint8)
    ok = np.isfinite(mm) & (mm >= 0) & (mm < 5000)
    lo = ok & (mm < 19.95)
    hi = ok & ~lo
    out[lo] = np.round(mm[lo] * 10).astype(np.uint8)
    out[hi] = (200 + np.clip(np.round((mm[hi] - 20) / 2), 0, 54)).astype(np.uint8)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    idx_path = os.path.join(OUT, 'index.json')
    try:
        index = json.load(open(idx_path))
    except Exception:
        index = {}
    have = set(f[:8] for f in os.listdir(OUT) if f.endswith('.png'))
    now = dt.datetime.now(dt.timezone.utc)
    new = 0
    for k in range(1, DAYS_BACK + 1):
        d = (now - dt.timedelta(days=k)).replace(hour=12, minute=0, second=0, microsecond=0)
        day = d.strftime('%Y%m%d')
        if day in have:
            continue
        url = URL.format(layer=LAYER, w=BBOX[0], s=BBOX[1], e=BBOX[2], n=BBOX[3], t=d.strftime('%Y-%m-%dT%H:%M:%SZ'))
        try:
            data = fetch(url)
            if not data.startswith(b'II') and not data.startswith(b'MM'):
                print('not available yet', day)
                continue
            mm, bbox = read_tiff(data)
        except Exception as e:
            print('failed', day, e)
            continue
        h, w = mm.shape
        if index.get('w') and (index['w'], index['h']) != (w, h):
            print('grid size changed, skipping', day, w, h)
            continue
        index.update({'bbox': bbox, 'w': w, 'h': h})
        Image.fromarray(encode(mm), 'L').save(os.path.join(OUT, day + '.png'), optimize=True)
        have.add(day)
        new += 1
        print('saved', day, w, 'x', h)
        time.sleep(0.5)
    index.update({'updated': now.strftime('%Y-%m-%dT%H:%MZ'), 'layer': LAYER, 'valid_hour_utc': 12,
                  'encoding': '0-199: v/10 mm; 200-254: 20+(v-200)*2 mm; 255: no data',
                  'days': sorted(have)})
    json.dump(index, open(idx_path + '.tmp', 'w'), separators=(',', ':'))
    os.replace(idx_path + '.tmp', idx_path)
    print('new analysis days:', new)


if __name__ == '__main__':
    main()
