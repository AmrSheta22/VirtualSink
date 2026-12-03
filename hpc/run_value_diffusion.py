"""Bounded, matched frozen-KV value-diffusion pilots. All GPU work is Slurm-only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from virtualsink.uptraining.data import sha256, TokenBlocks
from virtualsink.uptraining.native import load_native, set_window, set_diffusion
from virtualsink.uptraining.qwen import disable_sinks, parameter_groups
from virtualsink.uptraining.train import language_loss
from virtualsink.uptraining.frozen_window_sinks import capture_prefix, FrozenSinkDecoder
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix, prefix_digest


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def verify_source(root):
    for name, digest in json.loads((root/"source-sha256.json").read_text()).items():
        if sha256(root/"release"/name) != digest:
            raise ValueError(f"frozen source changed: {name}")
    return json.loads((root/"plan.json").read_text())


def gpu_setup(seed):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("GPU work requires an actual CUDA Slurm allocation")
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)


def datasets(plan, manifest):
    model_config=json.loads((Path(manifest["model_path"])/"config.json").read_text())
    return {s:TokenBlocks(Path(plan["data_dir"])/manifest["splits"][s]["file"],
                          plan["seq_len"],model_config["vocab_size"])
            for s in ("train","validation","test")}


def verify_identity(root):
    identity=json.loads((root/"identity.json").read_text())
    if identity["plan_sha256"] != sha256(root/"plan.json"):
        raise ValueError("plan changed")
    for name,digest in identity["assets"].items():
        if sha256(name) != digest:raise ValueError(f"asset changed: {name}")
    if sha256(root/"frozen-prefix.pt") != identity["prefix_file_sha256"]:
        raise ValueError("frozen prefix file changed")
    return identity


def prepare(root):
    plan=verify_source(root);gpu_setup(1729)
    manifest_path=Path(plan["data_dir"])/"manifest.json"
    manifest=json.loads(manifest_path.read_text());assets={str(manifest_path):sha256(manifest_path)}
    for entry in manifest["splits"].values():
        path=Path(plan["data_dir"])/entry["file"]
        if sha256(path)!=entry["sha256"]:raise ValueError("token checksum mismatch")
        assets[str(path)]=entry["sha256"]
    for path in sorted(Path(manifest["model_path"]).glob("*")):
        if path.name=="config.json" or path.suffix==".safetensors":assets[str(path)]=sha256(path)
    data=datasets(plan,manifest)
    model=load_native(manifest["model_path"],plan["chunk_size"]).cuda().eval()
    set_window(model,plan["capacity"]);disable_sinks(model)
    prefix_ids=torch.tensor(data["train"].tokens[:4].astype(np.int64),device="cuda")
    pairs=capture_prefix(model,prefix_ids)
    torch.save([(k.cpu(),v.cpu()) for k,v in pairs],root/"frozen-prefix.pt")
    # Independent existing decoder, including several evictions. Training IDs only.
    oracle=FrozenSinkDecoder(model,pairs)
    ids=data["train"][2].cuda()
    with torch.no_grad():
        expected=torch.cat([oracle.hidden(ids[i:i+32]) for i in range(0,len(ids),32)])
        install_frozen_prefix(model,pairs,plan["capacity"])
        actual=model.model(ids[None]).last_hidden_state[0]
        max_logit=0.;max_ce=0.
        for start in range(0,len(ids)-1,32):
            end=min(start+32,len(ids)-1)
            a=model.lm_head(actual[start:end]);b=model.lm_head(expected[start:end])
            max_logit=max(max_logit,(a-b).abs().max().item())
            ca=F.cross_entropy(a,ids[start+1:end+1],reduction="none")
            cb=F.cross_entropy(b,ids[start+1:end+1],reduction="none")
            max_ce=max(max_ce,(ca-cb).abs().max().item())
            torch.testing.assert_close(a,b,atol=.003,rtol=.0001)
        if max_ce>=.003:raise ValueError(f"frozen decoder CE gate failed: {max_ce}")
    write(root/"identity.json",dict(manifest=manifest,assets=assets,
        plan_sha256=sha256(root/"plan.json"),prefix_file_sha256=sha256(root/"frozen-prefix.pt"),
        prefix_tensor_sha256=prefix_digest(model),prefix_token_ids=prefix_ids.tolist(),
        prefix_source="first four training tokens, captured sequentially before optimization",
        gate=dict(passed=True,predictions=len(ids)-1,max_logit_error=max_logit,max_ce_error=max_ce,
                  reference="existing FrozenSinkDecoder, chunks32, training tokens only"),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    print("FROZEN_KV_GATE_PASSED",max_logit,max_ce,flush=True)


@torch.no_grad()
def evaluate(model,data,count,chunk):
    model.eval();losses=[];gate_sum=0.
    for index in range(count):
        loss,gates=language_loss(model,data[index][None].cuda(),chunk)
        losses.append(loss.item())
        gate_sum+=torch.stack([g.mean() for g in gates]).mean().item()
    return dict(ce=statistics.mean(losses),ppl=math.exp(statistics.mean(losses)),
                per_block_ce=losses,blocks=count,mean_physical_mass=gate_sum/count)


def run_trial(root,index,attempt):
    plan=verify_source(root);identity=verify_identity(root);case=plan["cases"][index]
    folder=root/"results"/case["id"]/f"attempt-{attempt}"
    folder.mkdir(parents=True,exist_ok=False)
    try:
        gpu_setup(case["seed"])
        model=load_native(identity["manifest"]["model_path"],plan["chunk_size"]).cuda()
        set_window(model,case["capacity"]);disable_sinks(model)
        if case["sink"]!="none":
            pairs=[(k.cuda(),v.cuda()) for k,v in torch.load(root/"frozen-prefix.pt",map_location="cpu")]
            install_frozen_prefix(model,pairs,case["capacity"],case["sink"]=="zero_value")
        set_diffusion(model,case["hops"],case["alpha"],case["mode"])
        frozen_hash=prefix_digest(model) if case["sink"]!="none" else None
        total_params=sum(p.numel() for p in model.parameters())
        groups=parameter_groups(model,"attention",plan["lr"],plan["lr"])
        if case["sink"]=="none":
            for p in groups[1]["params"]:p.requires_grad_(False)
        groups=[g for g in groups if any(p.requires_grad for p in g["params"])]
        opt=torch.optim.AdamW(groups,foreach=False)
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        model.gradient_checkpointing_enable()
        data=datasets(plan,identity["manifest"])
        order=plan["training_order"][str(case["seed"])]
        order_hash=hashlib.sha256(np.asarray(order,dtype="<i8").tobytes()).hexdigest()
        write(folder/"config.json",dict(case=case,plan_sha256=sha256(root/"plan.json"),
            source_manifest_sha256=sha256(root/"source-sha256.json"),identity_sha256=sha256(root/"identity.json"),
            training_order_sha256=order_hash,initial_prefix_sha256=frozen_hash,
            total_parameters=total_params,trainable_parameters=trainable,
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
            job=os.environ["SLURM_JOB_ID"],node=os.uname().nodename))
        initial=evaluate(model,data["validation"],plan["validation_blocks"],plan["chunk_size"])
        print("TRIAL_START",case["id"],"initial_ce",initial["ce"],flush=True)
        torch.cuda.reset_peak_memory_stats()
        timings=[];rows=[]
        with (folder/"metrics.jsonl").open("w") as log:
            for step in range(plan["steps"]):
                model.train();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
                began=time.monotonic();mean_loss=0.
                # Same deterministic data order and LR schedule in every matched arm.
                warmup=4
                scale=(step+1)/warmup if step<warmup else .5*(1+math.cos(math.pi*(step-warmup)/(plan["steps"]-warmup)))
                for group in opt.param_groups:group["lr"]=plan["lr"]*scale
                for micro in range(plan["accumulation"]):
                    idx=order[step*plan["accumulation"]+micro]
                    tokens=data["train"][idx][None].cuda()
                    loss,_=language_loss(model,tokens,plan["chunk_size"])
                    if not torch.isfinite(loss):raise FloatingPointError("nonfinite LM loss")
                    mean_loss+=loss.item()/plan["accumulation"]
                    (loss/plan["accumulation"]).backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();torch.cuda.synchronize();elapsed=time.monotonic()-began
                timings.append(elapsed)
                row=dict(step=step+1,lm_ce=mean_loss,grad_norm=norm.item(),step_seconds=elapsed,
                         lr=plan["lr"]*scale)
                rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
                write(folder/"progress.json",row)
                if (step+1)%4==0:print("TRAIN",case["id"],step+1,mean_loss,elapsed,flush=True)
        memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        final=evaluate(model,data["validation"],plan["validation_blocks"],plan["chunk_size"])
        test=evaluate(model,data["test"],plan["test_blocks"],plan["chunk_size"])
        if frozen_hash is not None and prefix_digest(model)!=frozen_hash:raise ValueError("frozen KV mutated")
        # Save only trained attention weights; backbone and frozen buffers are separately pinned.
        torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},folder/"adapter.pt")
        result=dict(case=case,steps=len(rows),input_tokens=plan["steps"]*plan["accumulation"]*plan["seq_len"],
            initial_validation=initial,final_validation=final,test=test,
            total_parameters=total_params,trainable_parameters=trainable,
            initial_prefix_sha256=frozen_hash,final_prefix_sha256=frozen_hash,
            training_order_sha256=order_hash,training_metrics_sha256=sha256(folder/"metrics.jsonl"),
            adapter_sha256=sha256(folder/"adapter.pt"),identity_sha256=sha256(root/"identity.json"),
            plan_sha256=sha256(root/"plan.json"),source_manifest_sha256=sha256(root/"source-sha256.json"),
            median_step_seconds=statistics.median(timings[2:]),step_seconds=timings,
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),memory=memory,
            timing_scope="forward/backward/optimizer and batch transfer, logging excluded, first two steps excluded from median",
            scope="32-step pilot, final weights, reset packed blocks; no streaming or definitive quality claim")
        write(folder/"complete.json",result)
        print("TRIAL_COMPLETE",case["id"],test["ce"],flush=True)
    except BaseException as exc:
        write(folder/"FAILED.json",dict(type=type(exc).__name__,message=str(exc),case=case))
        raise


def report(root):
    plan=verify_source(root);identity=verify_identity(root);results=[];missing=[]
    for case in plan["cases"]:
        outcomes=sorted((root/"results"/case["id"]).glob("attempt-*/complete.json"))
        if not outcomes:missing.append(case["id"]);continue
        p=outcomes[-1];row=json.loads(p.read_text())
        if row["case"]!=case or row["steps"]!=plan["steps"]:raise ValueError("case/budget mismatch")
        if row["identity_sha256"]!=sha256(root/"identity.json"):raise ValueError("identity mismatch")
        if row["plan_sha256"]!=sha256(root/"plan.json"):raise ValueError("plan mismatch")
        if row["source_manifest_sha256"]!=sha256(root/"source-sha256.json"):raise ValueError("source mismatch")
        if sha256(p.parent/"metrics.jsonl")!=row["training_metrics_sha256"]:raise ValueError("metrics hash mismatch")
        if sha256(p.parent/"adapter.pt")!=row["adapter_sha256"]:raise ValueError("adapter hash mismatch")
        if row["initial_prefix_sha256"]!=row["final_prefix_sha256"]:raise ValueError("prefix changed")
        for key in ("initial_validation","final_validation","test"):
            values=row[key]["per_block_ce"]
            if not all(math.isfinite(x) for x in values):raise ValueError("nonfinite loss")
            if abs(statistics.mean(values)-row[key]["ce"])>1e-10:raise ValueError("CE arithmetic")
        results.append(row)
    summary=dict(complete=not missing,missing=missing,results=results,identity=identity,
                 scope="pilot evidence only; compare paired seeds, same GPU class, fixed final step")
    if missing:
        write(root/"INCOMPLETE.json",summary)
        raise RuntimeError(f"{len(missing)} missing trials")
    baseline={r["case"]["seed"]:r for r in results if r["case"]["method"]=="frozen_swa"}
    metrics={}
    for method in plan["methods"]:
        rows=[r for r in results if r["case"]["method"]==method]
        differences=[r["test"]["ce"]-baseline[r["case"]["seed"]]["test"]["ce"] for r in rows]
        metrics[method]=dict(mean_test_ce=statistics.mean(r["test"]["ce"] for r in rows),
            paired_ce_differences=differences,mean_paired_ce_difference=statistics.mean(differences),
            mean_median_step_seconds=statistics.mean(r["median_step_seconds"] for r in rows))
    summary["metrics"]=metrics;write(root/"REPORT.json",summary)
    print(json.dumps(metrics,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","trial","report"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--index",type=int,default=0)
    p.add_argument("--attempt",type=int,default=1);a=p.parse_args()
    if a.action=="prepare":prepare(a.root)
    elif a.action=="trial":run_trial(a.root,a.index,a.attempt)
    else:report(a.root)


if __name__=="__main__":main()
