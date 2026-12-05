"""Register matched views and untouched layouts for the first-transfer study."""
from shape_dagger_study import ROOT, STUDY, SANDBOX, read, sha, write

DEST = STUDY/"viewpair-v1"
CASES = (2, 6)
WEIGHTS = "726c35f278d65337c80de5f4b60d06fac55450ff27f944f9121f43f6ec7c8305"

def register():
    plans = []
    fresh = []
    for i in CASES:
        parent = STUDY/f"curves-test-{i:02}.json"
        manifest = read(parent)
        case, = manifest["cases"]
        assert manifest["files"][case["shape_policy"]] == WEIGHTS
        assert sha(STUDY/"curves-v1/transport.pt") == WEIGHTS
        files = {}
        for path,digest in manifest["files"].items():
            new = path.replace("/curves-student-src/","/viewpair-src/")
            if new != path:
                actual = sha(STUDY/"viewpair-src"/new.split("/")[-1])
                assert actual == digest or new.endswith("/pour_recording.py")
                digest = actual
            files[new] = digest
        case = dict(case,record_opposite_detail=True)
        label = f"viewpair-frozen-{i:02}"
        out = STUDY/(label+".json")
        write(out,dict(run_authorized=True,files=files,cases=[case]))
        plans.append(dict(label=label,original_sha256=sha(parent),paired_manifest_sha256=sha(out)))
        for j,(dx,dy,src_delta) in enumerate(((.008,-.006,.007),(-.009,.007,-.006))):
            s=dict(case, name=f"viewpair-fresh-{i:02}-{j}",seed=821460+i*10+j)
            s["cup_world"]=[case["cup_world"][0]+dx,case["cup_world"][1]+dy,case["cup_world"][2]]
            sx,sy=case["source_xy"]
            s["source_xy"]=[-sx if j else sx+src_delta,sy+src_delta]
            s["swapped"]=(not case["swapped"]) if j else case["swapped"]
            fresh.append(s)
    write(DEST/"registration.json",dict(checkpoint_sha256=WEIGHTS,paired=plans,fresh=fresh,
        gate="Compare original, opposite and equal-weight fusion with the same frozen gain network. "
             "Count a benefit if a candidate lowers bottle-averaged early gain MAE without increasing premature brake calls, "
             "or improves visual brake timing with no additional premature or missed calls. "
             "Score the observation-time gain and deployed four-vote brake, censor on actual brake. "
             "Only then train a two-view observer and run the four fresh layouts."))

if __name__=="__main__":
    register()
