"""Расчёты пяти фаз проекта бронирования учебных комнат. Python 3."""
import itertools, random, json, math, datetime
from pathlib import Path
from collections import Counter
from statistics import median, geometric_mean

D = json.loads((Path(__file__).resolve().parents[1] / "data" / "inputs.json").read_text(encoding="utf-8"))
META3, CAP, HISTORY, META5, TASKS = (D[k] for k in ("meta3", "cap", "history", "meta5", "tasks"))
PROJECT_START, SEED, N = (D[k] for k in ("start", "seed", "n"))


def concept():
    """Fuzzy TOPSIS и коллективный МАИ."""
    importance = D["importance"]
    scores = D["scores"]
    n, m = len(scores), len(importance)
    triples = [[sorted(row) for row in alt] for alt in scores]
    weights = [sorted(row) for row in importance]
    max_u = [max(triples[i][j][2] for i in range(n)) for j in range(m)]
    v = [[[triples[i][j][k] / max_u[j] * weights[j][k] / 10
           for k in range(3)] for j in range(m)] for i in range(n)]
    ideal = [max(v[i][j][2] for i in range(n)) for j in range(m)]
    anti = [min(v[i][j][0] for i in range(n)) for j in range(m)]
    distance = lambda x, q: math.sqrt(sum((a-q)**2 for a in x) / 3)
    dp = [sum(distance(v[i][j], ideal[j]) for j in range(m)) for i in range(n)]
    dm = [sum(distance(v[i][j], anti[j]) for j in range(m)) for i in range(n)]
    topsis = [b/(a+b) for a,b in zip(dp,dm)]

    def relation(x,y):
        return 1+min(8,x-y) if x>=y else 1/(1+min(8,y-x))

    def matrix(data):
        size = len(data)
        a = [[geometric_mean(relation(x,y) for x,y in zip(data[i],data[j]))
              for j in range(size)] for i in range(size)]
        g = [geometric_mean(row) for row in a]
        p = [x/sum(g) for x in g]
        aw = [sum(a[i][j]*p[j] for j in range(size))/p[i] for i in range(size)]
        cr = (sum(aw)/size-size)/(size-1)/0.90
        return p,cr

    wp, cr0 = matrix(importance)
    local = [matrix([scores[i][j] for i in range(n)]) for j in range(m)]
    ahp = [sum(wp[j]*local[j][0][i] for j in range(m)) for i in range(n)]
    return dict(alternatives=D["alternatives"], topsis=topsis, ahp=ahp,
                criteria_weights=wp, cr=[cr0]+[v[1] for v in local])


def estimate():
    """Функциональный размер и трудоёмкость."""
    cases = D["use_cases"]
    moves = [sum(c["data_moves"][i] for c in cases) for i in range(4)]
    uucw = sum(5 if c["transactions"]<=3 else 10 if c["transactions"]<=7 else 15 for c in cases)
    expert = sum(median(c["hours"]) for c in cases)
    t = sum(weight*rating for _,weight,rating in D["technical"])
    e = sum(weight*rating for _,weight,rating in D["environment"])
    tcf, ecf = 0.6+0.01*t,1.4-0.03*e
    uaw = sum(D["actor_weights"])
    ucp = (uaw+uucw)*tcf*ecf
    return dict(cosmic=sum(moves), moves=moves, uaw=uaw, uucw=uucw,
                t_factor=t, e_factor=e, tcf=tcf, ecf=ecf,
                ucp=ucp, expert_hours=expert, ucp_hours=ucp*D["rate"],
                benchmark_hours=ucp*20)


def assignment():
    hours=[sorted(t[2])[1] for t in META3]
    best=None; feasible=0
    for a in itertools.product(range(3),repeat=len(META3)):
        load=[sum(h for h,k in zip(hours,a) if k==j) for j in range(3)]
        if any(x>c for x,c in zip(load,CAP)) or min(load)==0: continue
        feasible+=1
        penalty=sum(h*(5-t[3][k]) for t,h,k in zip(META3,hours,a))
        # Вторичный критерий — минимальный разрыв часов, далее лексикографически
        score=(penalty,max(load)-min(load),a)
        if best is None or score<best[0]: best=(score,load)
    if best is None: raise ValueError("Нет допустимого назначения")
    return dict(assign=list(best[0][2]), penalty=best[0][0], loads=best[1],feasible=feasible,tested=3**len(META3))

def mc():
    rng=random.Random(SEED); counts=[x[0] for x in HISTORY]; hours=[x[1] for x in HISTORY]
    if min(counts)<0 or min(hours)<0 or not any(counts) or not any(hours): raise ValueError("История должна быть неотрицательной, хотя бы одна неделя с положительным темпом и часами")
    rows=[]
    for i in range(N):
        left=len(META5); w1=0
        while left>0:
            left-=rng.choice(counts); w1+=1
        effort=sum(rng.triangular(a,c,b) for _,_,a,b,c,_ in META5)
        left=effort; w2=0
        while left>0:
            left-=rng.choice(hours); w2+=1
        rows.append([i+1,w1,round(effort,6),w2])
    def p80(xs): return sorted(xs)[math.ceil(.8*len(xs))-1]
    return dict(rows=rows,p80=[p80([r[1] for r in rows]),p80([r[3] for r in rows])],
                hist1=dict(Counter(r[1] for r in rows)),hist2=dict(Counter(r[3] for r in rows)))

def schedule():
    ids=[t[0] for t in TASKS]; ds={t[0]:t[2] for t in TASKS}
    preds={t[0]:t[3] for t in TASKS}; req={t[0]:t[4] for t in TASKS}
    succ={i:[j for j in ids if i in preds[j]] for i in ids}
    es={}; ef={}
    for i in ids:
        es[i]=max((ef[j] for j in preds[i]),default=0); ef[i]=es[i]+ds[i]
    cp=max(ef.values()); lf={}; ls={}
    for i in reversed(ids):
        lf[i]=min((ls[j] for j in succ[i]),default=cp); ls[i]=lf[i]-ds[i]
    slack={i:ls[i]-es[i] for i in ids}
    rules={
        "SLK":lambda i:slack[i],
        "FREE":lambda i:min((es[j] for j in succ[i]),default=cp)-ef[i],
        "LST":lambda i:ls[i],
        "LFT":lambda i:lf[i],
        "GRPW":lambda i:-(ds[i]+sum(ds[j] for j in succ[i])),
        "LPT":lambda i:-ds[i],
        "MIS":lambda i:-len(succ[i]),
        "GRD":lambda i:-ds[i]*sum(req[i]),
    }
    def serial(rank):
        done={}; busy=[set(),set(),set()]
        while len(done)<len(ids):
            eligible=[i for i in ids if i not in done and all(j in done for j in preds[i])]
            if not eligible: raise ValueError("Цикл зависимостей")
            i=min(eligible,key=lambda j:(rank[j],j))
            start=max((done[j][1] for j in preds[i]),default=0)
            while any(req[i][k] and any(day in busy[k] for day in range(start,start+ds[i])) for k in range(3)): start+=1
            end=start+ds[i]; done[i]=(start,end)
            for k in range(3):
                if req[i][k]: busy[k].update(range(start,end))
        return max(e for s,e in done.values()),done
    trials=[]
    for name,key in rules.items():
        order=sorted(ids,key=lambda i:(key(i),i)); trials.append((name,*serial({i:k for k,i in enumerate(order)})))
    rng=random.Random(SEED)
    for n in range(200):
        order=ids[:]; rng.shuffle(order)
        trials.append((f"Random {n+1}",*serial({i:k for k,i in enumerate(order)})))
    best=min(trials,key=lambda t:t[1]); result=best[2]
    # Независимые проверки допустимости и нижней границы
    for i in ids:
        assert all(result[j][1]<=result[i][0] for j in preds[i])
    for day in range(best[1]):
        for k in range(3):
            assert sum(req[i][k] for i in ids if result[i][0]<=day<result[i][1])<=1
    load=[sum(ds[i]*req[i][k] for i in ids) for k in range(3)]
    def date(day):
        x=datetime.date.fromisoformat(PROJECT_START); n=0
        while n<day:
            x+=datetime.timedelta(days=1)
            if x.weekday()<5:n+=1
        return x.isoformat()
    return dict(cp=cp,best=best[0],makespan=best[1],load=load,
          lower_bound=max(cp,max(load)),workhours=sum(load)*8,
          metrics=[[i,es[i],ef[i],ls[i],lf[i],slack[i],*result[i],date(result[i][0]),date(result[i][1]-1)] for i in ids],
          trials=[[name,length] for name,length,_ in trials], finish=date(best[1]-1))

if __name__ == "__main__":
    a, f, s = assignment(), mc(), schedule()
    # Сводка: полные выборки и порядки приведены в каталогах фаз 4 и 5.
    result = {
        "phase1": concept(), "phase2": a, "phase3": estimate(),
        "phase4": {k:v for k,v in f.items() if k != "rows"},
        "phase5": {k:v for k,v in s.items() if k not in ("metrics","trials")}
    }
    print(json.dumps(result,ensure_ascii=False,indent=2))
