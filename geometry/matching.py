from .common import *
import torch
from models.roma import load_roma, roma_pair


def run(tag, targets):
    prepare()
    cv2.setNumThreads(2)
    torch.set_num_threads(8)
    torch.manual_seed(42)
    out = BASE / "matches" / tag
    out.mkdir(parents=True)
    directed = []
    with prediction_inputs_only():
        model = load_roma()
        for fid in targets:
            _, ids = window_for(fid)
            for i in select_references(ids.index(fid), len(ids), 4):
                ref = ids[i]
                a, b = sorted((fid, ref))
                key = a + "_" + b + ".npz"
                if not (out / key).exists():
                    print("RoMa", a, b, flush=True)
                    savez(out / key, **roma_pair(model, image(a), image(b)))
                directed.append(
                    dict(
                        target_frame_id=fid,
                        reference_frame_id=ref,
                        matches_file=key,
                        reverse_directions=a != fid,
                        height=2008,
                        width=3008,
                    )
                )
    pd.DataFrame(directed).to_csv(out / "pairs.csv", index=False)
    write(out / "execution.json", model._fullframe_metadata)
    seal(out, "image_matches.commit.json")
