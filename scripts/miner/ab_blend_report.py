"""Face-blend A/B report: graded takes on MIID_AB_BLEND_SLOTS slots, split by the
request's arm (record generation.ab_arm). Run from the repo root."""
import glob, json, re, statistics as S, collections
arms = collections.defaultdict(list)
for f in glob.glob("miner_requests/*/*/record.json"):
    d = json.load(open(f)); arm = (d.get("generation") or {}).get("ab_arm")
    if not arm: continue
    for v in d.get("variation_report") or []:
        g = v.get("grade")
        if v["variation_type"] != "pose_edit+expression_edit" or not g: continue
        arms[arm].append(dict(score=g["score"], brk=bool(g.get("breaks")), sim=v.get("identity_similarity") or 0,
                              blended=bool((v.get("blend") or {}).get("applied")),
                              id0=bool(re.search(r"Identity 0", g.get("comment", "")))))
for arm in ("blend", "no_blend"):
    r = arms[arm]
    if not r: print(arm, "no graded takes yet"); continue
    print(f"{arm:9s} n={len(r):3d} mean grade {S.mean(x['score'] for x in r):.2f}  "
          f"detector broken {sum(x['brk'] for x in r)}/{len(r)}  identity<0.6 {sum(x['sim']<0.6 for x in r)}  "
          f"grader identity 0: {sum(x['id0'] for x in r)}  blend applied {sum(x['blended'] for x in r)}")
