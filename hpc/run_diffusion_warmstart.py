"""Matched long-adaptation experiment; frozen KV, fixed final step, fresh test blocks."""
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

from run_value_diffusion import (write, verify_source, verify_identity, gpu_setup,
                                 datasets, prepare)
from virtualsink.uptraining.data import sha256
from virtualsink.uptraining.native import load_native, set_window, set_diffusion, set_diffusion_mix
from virtualsink.uptraining.qwen import disable_sinks, parameter_groups
from virtualsink.uptraining.train import language_loss
from virtualsink.uptraining.frozen_prefix import install_frozen_prefix, prefix_digest
from virtualsink.uptraining.value_diffusion import scheduled_mix


def mix_for(case, completed):
    return scheduled_mix(completed,128) if case["method"]=="gradual_k2" else 1.0


def preflight(root):
    prepare(root)
    plan=verify_source(root);identity=verify_identity(root)
    case=next(c for c in plan["cases"] if c["method"]=="gradual_k2")
    gpu_setup(case["seed"]);model,_=load_case(root,case,plan,identity);model.eval()
    ids=datasets(plan,identity["manifest"])["train"][2][None].cuda()
    with torch.no_grad():
        actual=model.model(ids).last_hidden_state
        set_diffusion(model,1,.1)
        expected=model.model(ids).last_hidden_state
    if not torch.equal(actual,expected):raise ValueError("mix0 is not bitwise frozen-SWA equivalent")
    identity["warmstart_gate"]=dict(mix0_bitwise_equal=True,training_positions=ids.numel())
    write(root/"identity.json",identity)
    print("WARMSTART_ZERO_MIX_BITWISE_PASSED",flush=True)


@torch.no_grad()
def score(model,data,indices,chunk):
    model.eval();values=[]
    for index in indices:
        loss,_=language_loss(model,data[index][None].cuda(),chunk)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite evaluation loss")
        values.append(loss.item())
    mean=statistics.mean(values)
    return dict(ce=mean,ppl=math.exp(mean),indices=indices,per_block_ce=values)


def configure_case_diffusion(model,case):
    """Layer selection changes propagation only; all attention projections still train."""
    set_diffusion(model,case["hops"],case.get("alpha",.1),mix=mix_for(case,0))
    if "diffusion_layers" in case:
        selected=case["diffusion_layers"]
        if (len(set(selected))!=len(selected) or any(isinstance(i,bool) or not isinstance(i,int)
                or not 0<=i<len(model.model.layers) for i in selected)):
            raise ValueError("invalid diffusion layer selection")
        for i,layer in enumerate(model.model.layers):
            if i not in selected:layer.self_attn.diffusion_steps=1


def load_case(root,case,plan,identity):
    model=load_native(identity["manifest"]["model_path"],plan["chunk_size"]).cuda()
    set_window(model,case["capacity"]);disable_sinks(model)
    pairs=[(k.cuda(),v.cuda()) for k,v in torch.load(root/"frozen-prefix.pt",map_location="cpu")]
    install_frozen_prefix(model,pairs,case["capacity"],position_capacity=case.get("sink_position_capacity"))
    if prefix_digest(model)!=identity["prefix_tensor_sha256"]:raise ValueError("prefix identity mismatch")
    configure_case_diffusion(model,case)
    groups=[g for g in parameter_groups(model,"attention",plan["lr"],plan["lr"]) if g["params"]]
    optimizer=torch.optim.AdamW(groups,foreach=False)
    model.gradient_checkpointing_enable()
    return model,optimizer


def trial(root,index,attempt,resume_from,post_training=None):
    plan=verify_source(root);identity=verify_identity(root);case=plan["cases"][index]
    gpu_setup(case["seed"]);folder=root/"results"/case["id"]/f"attempt-{attempt}"
    folder.mkdir(parents=True,exist_ok=False)
    try:
        model,opt=load_case(root,case,plan,identity);data=datasets(plan,identity["manifest"])
        order=plan["training_order"][str(case["seed"])]
        if len(order)!=plan["steps"]*plan["accumulation"] or len(set(order))!=len(order):
            raise ValueError("training order must have exact budget without repetition")
        order_sha=hashlib.sha256(np.asarray(order,dtype="<i8").tobytes()).hexdigest()
        token_hash=hashlib.sha256()
        for i in order:token_hash.update(data["train"][i].numpy().astype("<i8").tobytes())
        provenance=dict(case=case,plan_sha256=sha256(root/"plan.json"),
            source_manifest_sha256=sha256(root/"source-sha256.json"),identity_sha256=sha256(root/"identity.json"),
            training_order_sha256=order_sha,training_tokens_sha256=token_hash.hexdigest(),
            initial_prefix_sha256=prefix_digest(model),
            total_parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        if "diffusion_layers" in case:
            provenance["layer_configuration"]=[dict(layer=i,hops=l.self_attn.diffusion_steps,
                alpha=l.self_attn.diffusion_alpha,mix=l.self_attn.diffusion_mix,
                sink_position_window=l.self_attn.frozen_position_window) for i,l in enumerate(model.model.layers)]
        write(folder/"config.json",dict(provenance,job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),node=os.uname().nodename,
            resume_from=str(resume_from) if resume_from else None))
        rows=[];curve=[];completed=0
        if resume_from:
            # Recovery is confined to another attempt of this exact frozen case.
            if not resume_from.resolve().is_relative_to((root/"results"/case["id"]).resolve()):
                raise ValueError("resume checkpoint must belong to this case")
            saved=torch.load(resume_from,map_location="cpu")
            if saved["provenance"]!=provenance:raise ValueError("resume configuration/source mismatch")
            result=model.load_state_dict(saved["attention"],strict=False)
            if result.unexpected_keys:raise ValueError("unexpected adapter keys")
            opt.load_state_dict(saved["optimizer"])
            completed=saved["completed"];rows=saved["rows"];curve=saved["curve"]
            torch.set_rng_state(saved["rng"]);torch.cuda.set_rng_state_all(saved["cuda_rng"])
            del saved
        else:
            curve.append(dict(step=0,mix=mix_for(case,0),validation=score(model,data["validation"],
                plan["validation_indices"],plan["chunk_size"])))
        print("TRIAL_START",case["id"],"completed",completed,"initial_ce",curve[0]["validation"]["ce"],flush=True)

        def save_checkpoint():
            tmp=folder/"checkpoint.tmp"
            torch.save(dict(provenance=provenance,completed=completed,rows=rows,curve=curve,
                attention={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
                optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp)
            tmp.replace(folder/"checkpoint.pt")

        torch.cuda.reset_peak_memory_stats();began=time.monotonic()
        with (folder/"metrics.jsonl").open("w") as log:
            for row in rows:log.write(json.dumps(row)+"\n")
            log.flush()
            for step in range(completed,plan["steps"]):
                mix=mix_for(case,step);set_diffusion_mix(model,mix)
                model.train();opt.zero_grad(set_to_none=True)
                warmup=32
                scale=(step+1)/warmup if step<warmup else .5*(1+math.cos(math.pi*(step-warmup)/(plan["steps"]-warmup)))
                for g in opt.param_groups:g["lr"]=plan["lr"]*scale
                torch.cuda.synchronize();started=time.monotonic();lm=0.
                for micro in range(plan["accumulation"]):
                    tokens=data["train"][order[step*plan["accumulation"]+micro]][None].cuda()
                    loss,_=language_loss(model,tokens,plan["chunk_size"])
                    if not torch.isfinite(loss):raise FloatingPointError("nonfinite training loss")
                    lm+=loss.item()/plan["accumulation"]
                    (loss/plan["accumulation"]).backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();torch.cuda.synchronize();duration=time.monotonic()-started
                completed=step+1
                row=dict(step=completed,training_mix=mix,next_mix=mix_for(case,completed),
                    lm_ce=lm,grad_norm=norm.item(),lr=plan["lr"]*scale,step_seconds=duration)
                rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
                write(folder/"progress.json",dict(row,elapsed_seconds=time.monotonic()-began,
                    estimated_training_seconds_left=(plan["steps"]-completed)*statistics.mean(r["step_seconds"] for r in rows[-32:]),
                    excludes="remaining validation, checkpoint I/O, final test, queue"))
                if completed%16==0:print("TRAIN",case["id"],completed,"mix",mix,"ce",lm,"seconds",duration,flush=True)
                if completed in plan["validation_steps"]:
                    set_diffusion_mix(model,mix_for(case,completed))
                    item=dict(step=completed,mix=mix_for(case,completed),validation=score(model,
                        data["validation"],plan["validation_indices"],plan["chunk_size"]))
                    curve.append(item);write(folder/"validation.json",curve)
                    if prefix_digest(model)!=identity["prefix_tensor_sha256"]:raise ValueError("frozen KV mutated")
                    print("VALIDATION",case["id"],completed,item["validation"]["ce"],flush=True)
                if completed%128==0:save_checkpoint()
        set_diffusion_mix(model,1.0)
        test=score(model,data["test"],plan["test_indices"],plan["chunk_size"])
        if prefix_digest(model)!=identity["prefix_tensor_sha256"]:raise ValueError("frozen KV mutated")
        # Final checkpoint also records buffers so their hashes can be independently reconstructed.
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items() if "frozen_sink_" in k},folder/"final-prefix.pt")
        result=dict(provenance,steps=completed,input_tokens=completed*plan["accumulation"]*plan["seq_len"],
            final_mix=1.,initial_validation=curve[0]["validation"],final_validation=curve[-1]["validation"],
            validation_curve=curve,test=test,final_prefix_sha256=prefix_digest(model),
            final_prefix_file_sha256=sha256(folder/"final-prefix.pt"),metrics_sha256=sha256(folder/"metrics.jsonl"),
            checkpoint_sha256=sha256(folder/"checkpoint.pt"),
            median_step_seconds=statistics.median(r["step_seconds"] for r in rows[2:]),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
            scope=plan.get("scope","fixed final512 updates; fresh test blocks16..79; reset packed blocks, no streaming claim"))
        if post_training is not None:
            result["extra_evaluation"]=post_training(model,folder,plan,identity,case)
            if prefix_digest(model)!=identity["prefix_tensor_sha256"]:raise ValueError("post-evaluation frozen KV mutated")
        write(folder/"complete.json",result)
        print("TRIAL_COMPLETE",case["id"],"test_ce",test["ce"],flush=True)
    except BaseException as exc:
        write(folder/"FAILED.json",dict(type=type(exc).__name__,message=str(exc),case=case))
        raise


def report(root):
    plan=verify_source(root);identity=verify_identity(root);results=[];missing=[]
    for case in plan["cases"]:
        paths=sorted((root/"results"/case["id"]).glob("attempt-*/complete.json"))
        if not paths:missing.append(case["id"]);continue
        path=paths[-1];row=json.loads(path.read_text());folder=path.parent
        assert row["case"]==case and row["steps"]==512 and row["final_mix"]==1
        assert row["identity_sha256"]==sha256(root/"identity.json")
        assert row["plan_sha256"]==sha256(root/"plan.json")
        assert row["source_manifest_sha256"]==sha256(root/"source-sha256.json")
        assert row["initial_prefix_sha256"]==row["final_prefix_sha256"]==identity["prefix_tensor_sha256"]
        for name,field in [("metrics.jsonl","metrics_sha256"),("checkpoint.pt","checkpoint_sha256"),
                           ("final-prefix.pt","final_prefix_file_sha256")]:assert sha256(folder/name)==row[field]
        metrics=[json.loads(x) for x in (folder/"metrics.jsonl").read_text().splitlines()]
        assert [m["step"] for m in metrics]==list(range(1,513))
        assert row["input_tokens"]==524288
        assert [v["step"] for v in row["validation_curve"]]==[0]+plan["validation_steps"]
        for m in metrics:
            assert m["training_mix"]==mix_for(case,m["step"]-1)
            assert all(math.isfinite(m[k]) for k in ["lm_ce","grad_norm","step_seconds"])
        for score in [v["validation"] for v in row["validation_curve"]]+[row["test"]]:
            assert all(math.isfinite(v) for v in score["per_block_ce"])
            assert abs(statistics.mean(score["per_block_ce"])-score["ce"])<1e-10
        assert row["test"]["indices"]==plan["test_indices"]
        results.append(row)
    payload=dict(complete=not missing,missing=missing,results=results)
    if missing:
        write(root/"INCOMPLETE.json",payload);raise RuntimeError(f"{len(missing)} missing outcomes")
    base={r["case"]["seed"]:r for r in results if r["case"]["method"]=="frozen_swa"}
    aggregate={}
    for method in plan["methods"]:
        rows=[r for r in results if r["case"]["method"]==method]
        deltas=[r["test"]["ce"]-base[r["case"]["seed"]]["test"]["ce"] for r in rows]
        aggregate[method]=dict(mean_test_ce=statistics.mean(r["test"]["ce"] for r in rows),paired_ce_differences=deltas)
    payload["aggregate"]=aggregate;write(root/"REPORT.json",payload)
    print(json.dumps(aggregate,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","trial","report"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--index",type=int,default=0)
    p.add_argument("--attempt",type=int,default=1);p.add_argument("--resume-from",type=Path)
    a=p.parse_args()
    if a.action=="prepare":preflight(a.root)
    elif a.action=="trial":trial(a.root,a.index,a.attempt,a.resume_from)
    else:report(a.root)


if __name__=="__main__":main()
