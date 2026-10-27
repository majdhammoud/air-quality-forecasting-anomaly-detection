"""Download unchanged public OpenAQ files; resume safely and record provenance."""
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
BASE = 'https://openaq-data-archive.s3.amazonaws.com/'
NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}

def get(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)

def inventory(location):
    args = {'list-type': '2', 'prefix': f'records/csv.gz/locationid={location}/'}
    items = []
    while True:
        root = ET.fromstring(get(BASE + '?' + urllib.parse.urlencode(args)))
        for item in root.findall('s:Contents', NS):
            key = item.findtext('s:Key', namespaces=NS)
            if key.endswith('.csv.gz') and any(f'year={y}/' in key for y in range(2016, 2026)):
                items.append((key, int(item.findtext('s:Size', namespaces=NS))))
        token = root.findtext('s:NextContinuationToken', namespaces=NS)
        if not token:
            return items
        args['continuation-token'] = token

def download(item):
    key, size = item
    path = RAW / key
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != size:
        data = get(BASE + key)
        if len(data) != size:
            raise ValueError(f'Size mismatch: {key}')
        gzip.decompress(data)  # integrity check before committing
        tmp = path.with_suffix('.part')
        tmp.write_bytes(data)
        tmp.replace(path)
    data = path.read_bytes()
    return {'key': key, 'url': BASE + key, 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    items = inventory(2178) + inventory(8118)
    print(f'Archive inventory: {len(items):,} files, {sum(i[1] for i in items)/1e6:.1f} MB compressed', flush=True)
    manifest = []
    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        for record in pool.map(download, items):
            manifest.append(record)
            if len(manifest) % 500 == 0:
                print(f'Downloaded/verified {len(manifest):,}/{len(items):,}', flush=True)
    (RAW / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    # Concatenation only: preserve raw field values and duplicates, add source file.
    output = RAW / 'openaq_2016_2025_raw.csv'
    count = 0
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = None
        for record in sorted(manifest, key=lambda r: r['key']):
            with gzip.open(RAW / record['key'], 'rt', encoding='utf-8', newline='') as src:
                reader = csv.DictReader(src)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=reader.fieldnames + ['source_file'])
                    writer.writeheader()
                for row in reader:
                    row['source_file'] = record['key']
                    writer.writerow(row)
                    count += 1
    summary = {'rows': count, 'files': len(manifest), 'csv_bytes': output.stat().st_size,
               'compressed_bytes': sum(x['bytes'] for x in manifest),
               'locations': [2178, 8118], 'archive_partition_years': [2016, 2025]}
    (RAW / 'download_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
