from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from effort_predictor.public_data import import_pure
p=argparse.ArgumentParser();p.add_argument("--input",default="data/external/PURE/XMLZIPFile");p.add_argument("--output",default="data/public_candidates")
a=p.parse_args();print(json.dumps(import_pure(a.input,a.output),ensure_ascii=False,indent=2))
