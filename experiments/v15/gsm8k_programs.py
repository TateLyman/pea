"""PEA-015: executable template induction from GSM8K training traces.
A small symbolic/retrieval baseline, not Kimi or general reasoning parity.
All official test questions are scored, including unparseable cases.
"""
import argparse, ast, collections, hashlib, json, re, time, resource
from fractions import Fraction
from pathlib import Path
import numpy as np

NUM=re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TRACE=re.compile(r"<<([^<>]+?)=([^<>]+?)>>")
CONST={Fraction(i) for i in (0,1,2,3,4,5,6,7,8,10,12,24,30,52,60,100,365,1000)}
def numbers(q):return [Fraction(x.replace(',','')) for x in NUM.findall(q)]
def answer(s):return Fraction(s.split('####')[-1].strip().replace(',','').replace('$',''))
def norm(q):return NUM.sub(' NUM ',q.lower())
def op(k,x,y):
    if k=='add':return x+y
    if k=='sub':return x-y
    if k=='mul':return x*y
    if k=='div':return x/y
    raise ValueError(k)
def parse_expr(text,vars,prior):
    text=text.replace(',','').replace('$','').strip()
    if len(text)>200:raise ValueError('long expression')
    def literal(v):
        if v in prior:return ('r',prior.index(v))
        if v in vars:return ('n',vars.index(v))
        if v in CONST:return ('c',str(v))
        raise ValueError('unbound number')
    def parse(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            return literal(Fraction(str(n.value)))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return ('sub',('c','0'),parse(n.operand))
        if isinstance(n,ast.BinOp):
            k={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div'}.get(type(n.op))
            if k:return (k,parse(n.left),parse(n.right))
        raise ValueError('unsupported expression')
    return parse(ast.parse(text,mode='eval').body)
def execute(program,nums):
    prior=[]
    def ev(e):
        k=e[0]
        if k=='n':return nums[e[1]]
        if k=='r':return prior[e[1]]
        if k=='c':return Fraction(e[1])
        v=op(k,ev(e[1]),ev(e[2]))
        if v.numerator.bit_length()>256 or v.denominator.bit_length()>256:raise ValueError('value cap')
        return v
    for expr in program:prior.append(ev(expr))
    if not prior:raise ValueError('empty program')
    return prior[-1]
def extract(q,a):
    nums=numbers(q);prior=[];program=[]
    try:
        for lhs,rhs in TRACE.findall(a):
            p=parse_expr(lhs,nums,prior);program.append(p)
            result=execute(program,nums)
            if result!=Fraction(rhs.strip().replace(',','').replace('$','')):return None
            prior.append(result)
        if program and prior[-1]==answer(a):return tuple(program)
    except (ValueError,IndexError,ZeroDivisionError,SyntaxError,OverflowError):pass
    return None
def smoke():
    p=extract('There are 5 bags with 3 apples each. Give away 2.','<<5*3=15>><<15-2=13>>\n#### 13')
    assert p and execute(p,numbers('There are 7 bags with 4 apples each. Give away 3.'))==25
    assert extract('There are 8.','<<8+999=1007>>\n#### 1007') is None
    assert extract('There are 5 and 3.','<<5*3=99>>\n#### 99') is None
    assert extract('There are 5 and 3.','<<5*3=15>>\n#### 16') is None
def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--out',default='output/v15.json');a=p.parse_args();smoke()
    if a.self_test:print('compiler and safety fixtures passed');return
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    t=time.perf_counter();ds='openai/gsm8k';rev=HfApi().dataset_info(ds).sha
    data=load_dataset(ds,'main',revision=rev)
    train=data['train'];test=data['test'];qtrain=[];templates=[];answers=[];trainhash=[]
    for row in train:
        prog=extract(row['question'],row['answer'])
        if prog is None:continue
        qtrain.append(norm(row['question']));templates.append(prog);answers.append(answer(row['answer']));trainhash.append(hashlib.sha256(row['question'].encode()).hexdigest())
    if len(templates)<5:raise RuntimeError('too few compiled training programs')
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32,max_features=30000)
    X=vectorizer.fit_transform(qtrain)
    nn=NearestNeighbors(n_neighbors=5,metric='cosine',algorithm='brute',n_jobs=1).fit(X)
    queries=vectorizer.transform([norm(row['question']) for row in test]);rows=[]
    for start in range(0,len(test),64):
        dist,ind=nn.kneighbors(queries[start:start+64])
        for j,(dd,ii) in enumerate(zip(dist,ind)):
            i=start+j;row=test[i];q=row['question'];nums=numbers(q)
            pred=None;chosen=None
            # Rank candidate templates using train-only neighborhood weights.
            scores=collections.Counter();first={}
            for rank,(d,k) in enumerate(zip(dd,ii)):
                pr=templates[k];scores[pr]+=max(0,1-float(d));first.setdefault(pr,rank)
            for pr in sorted(scores,key=lambda pr:(-scores[pr],first[pr])):
                try:pred=execute(pr,nums);chosen=pr;break
                except (IndexError,ZeroDivisionError,ValueError):continue
            direct=answers[ii[0]]
            try:gold=answer(row['answer'])
            except (ValueError,ZeroDivisionError):gold=None
            # Test annotations are consulted only after predictions, for compiler coverage.
            oracle=extract(q,row['answer'])
            rows.append(dict(i=i,question_sha256=hashlib.sha256(q.encode()).hexdigest(),gold=str(gold),direct=str(direct),program_answer=str(pred),direct_correct=gold is not None and direct==gold,program_correct=gold is not None and pred==gold,executable=chosen is not None,trace_compilable=oracle is not None,neighbors=[int(k) for k in ii],selected_template=chosen))
    report=dict(dataset=ds,revision=rev,train_total=len(train),train_compiled=len(templates),unique_templates=len(set(templates)),test_total=len(test),direct_correct=sum(r['direct_correct'] for r in rows),program_correct=sum(r['program_correct'] for r in rows),execution_coverage=sum(r['executable'] for r in rows),test_trace_compilable=sum(r['trace_compilable'] for r in rows),train_hashes=trainhash,seconds=time.perf_counter()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows,scope='GSM8K all test; retrieval over train-derived executable templates, not a frontier model; same eligible training corpus for direct nearest answer and executable baseline; training traces supply program structure, not equal information; runtime memory includes training index; no Kimi equivalence')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ('rows','train_hashes')},flush=True)
if __name__=='__main__':main()
