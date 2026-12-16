"""PEA-038: pinned checkpoint metadata budget audit (no weights downloaded)."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import requests
MODEL="moonshotai/Kimi-K3.1-Pro"
REV="80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
CAP=2_000_000_000
def category(k):
    if ".experts." in k:return "routed_experts"
    if "lm_head." in k:return "output_head"
    if "embed_tokens." in k:return "token_embeddings"
    if "vision" in k:return "vision"
    if ".shared_expert" in k:return "shared_experts"
    if ".gate." in k or "router" in k:return "router"
    if "attn" in k or "attention" in k:return "attention"
    return "other"
def budget(total,head,active,expert):
    return dict(cap=CAP,checkpoint_bytes=total,checkpoint_to_cap=total/CAP,
        fraction_available=CAP/total,head_bytes=head,head_to_cap=head/CAP,
        active_expert_bytes_per_token=active*expert,ideal_external_read_bytes_per_token=max(0,active*expert-CAP),
        ideal_bandwidth_for_20_tok_s=max(0,active*expert-CAP)*20)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="output/budget.json");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    assert budget(200,20,3,10)["active_expert_bytes_per_token"]==30
    if a.self_test:print("budget fixture passed");return
    base=f"https://huggingface.co/{MODEL}/resolve/{REV}/"
    def fetch(n):
        r=requests.get(base+n,timeout=(20,120));r.raise_for_status()
        return r.json(),hashlib.sha256(r.content).hexdigest()
    cfg,ch=fetch("config.json");idx,ih=fetch("model.safetensors.index.json")
    text=cfg.get("text_config",cfg);mapping=idx["weight_map"];meta=idx["metadata"]
    total=int(meta["total_size"]);assert total>CAP
    counts=collections.Counter(category(k) for k in mapping)
    shards=collections.Counter(mapping.values())
    names=[k for k in mapping if k.endswith("lm_head.weight")]
    assert len(names)==1
    # Only one actual tensor header; request exact ranges, fail closed.
    import re,struct
    from urllib.parse import quote
    headers={}
    def read(shard,off,n):
        assert 0<n<=8*1024**2
        with requests.get(base+quote(shard,safe="/"),headers={"Range":f"bytes={off}-{off+n-1}","Accept-Encoding":"identity"},stream=True,timeout=(20,90)) as r:
            m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
            assert r.status_code==206 and m and tuple(map(int,m.groups()[:2]))==(off,off+n-1)
            b=r.raw.read(n+1);assert len(b)==n;return b
    def tensor_header(name):
        shard=mapping[name]
        if shard not in headers:
            n=struct.unpack("<Q",read(shard,0,8))[0]
            headers[shard]=json.loads(read(shard,8,n))
        return headers[shard][name]
    head=tensor_header(names[0])
    head_bytes=head["data_offsets"][1]-head["data_offsets"][0]
    # Identify exactly indexed layers and expert IDs, not guessed counts.
    routed=collections.defaultdict(set);projs=collections.Counter()
    for k in mapping:
        m=re.search(r"\.layers\.(\d+)\..*?\.experts\.(\d+)\.(w[123])\.weight_packed$",k)
        if m:
            l,e,proj=m.groups();routed[int(l)].add(int(e));projs[proj]+=1
    assert routed
    k=int(text["num_experts_per_token"]);d=int(text["routed_expert_hidden_size"])
    # Measure actual complete expert tensor headers: never assume square projections.
    sampled=[]
    for layer in [min(routed),sorted(routed)[len(routed)//2],max(routed)]:
        for eid in [min(routed[layer]),max(routed[layer])]:
            prefix=f"language_model.model.layers.{layer}.block_sparse_moe.experts.{eid}."
            names2=[key for key in mapping if key.startswith(prefix)]
            assert names2
            tensors={key[len(prefix):]:tensor_header(key) for key in names2}
            size=sum(t["data_offsets"][1]-t["data_offsets"][0] for t in tensors.values())
            sampled.append(dict(layer=layer,expert=eid,bytes=size,tensors=tensors))
    sizes=sorted(set(e["bytes"] for e in sampled))
    assert len(sizes)==1, sizes
    expert=sizes[0]
    assert all(len(ids)==int(text["num_experts"]) for ids in routed.values())
    active=len(routed)*k
    report=dict(model=MODEL,revision=REV,config_sha256=ch,index_sha256=ih,index_metadata=meta,
        indexed_tensor_count=len(mapping),unique_shards=len(shards),category_tensor_counts=counts,
        routed_layer_count=len(routed),routed_layers=sorted(routed),expert_count_per_layer=sorted(set(map(len,routed.values()))),
        packed_projection_counts=projs,head_metadata=head,sampled_expert_headers=sampled,previous_assumed_expert_bytes=17547264,
        config_selected={k:v for k,v in text.items() if k in ["num_hidden_layers","hidden_size","vocab_size","num_experts","num_experts_per_token","routed_expert_hidden_size","max_position_embeddings","num_attention_heads","num_key_value_heads","kv_lora_rank","qk_rope_head_dim"]},
        budget=budget(total,head_bytes,active,expert),
        storage_scenarios=[dict(runtime_reserved_bytes=r,available_weight_bytes=CAP-r,checkpoint_to_weight_budget=total/(CAP-r),head_to_weight_budget=head_bytes/(CAP-r)) for r in [0,100_000_000,250_000_000,500_000_000,1_000_000_000]],
        scope="Exact pinned checkpoint index metadata and sampled real tensor headers, not an independently summed byte count of all shards. Counts of named tensors are not bytes. Expert IO bound assumes all experts match sampled complete expert byte sizes, ordinary decoding of distinct complete experts, all 2GB available as retained cache, no compression/prefetch/speculation/cross-token reuse, ignores all other compute/weights. Does not establish impossibility for other architectures.")
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=="__main__":main()
