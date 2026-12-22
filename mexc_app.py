import os,time,threading,requests,numpy as np
from flask import Flask,render_template_string

app=Flask(__name__)
symbols=("SOL","AAVE","FIGHT","ADA","DUSK","BTW","JELLYJELLY")
states={s:{"status":"Загрузка данных MEXC"} for s in symbols}
def scan(symbol):
        state=states[symbol]
        try:
            errors=[]
            d=None
            for host in ("https://contract.mexc.com","https://api.mexc.com"):
                try:
                    r=requests.get(host+"/api/v1/contract/kline/"+symbol+"_USDT",params={"interval":"Min1"},headers={"Accept":"application/json","User-Agent":"MEXCQuantAnalytics/1.0"},timeout=15)
                    r.raise_for_status()
                    payload=r.json()
                    candidate=payload.get("data")
                    if not isinstance(candidate,dict) or not all(k in candidate for k in ("close","high","low","time")):
                        raise ValueError(str(payload.get("message",payload.get("msg","Нет свечей")))+" code="+str(payload.get("code")))
                    if len(candidate["close"])<100: raise ValueError("Недостаточно свечей")
                    if time.time()-float(candidate["time"][-1])>180: raise ValueError("Устаревшие свечи")
                    d=candidate
                    break
                except Exception as e:
                    errors.append(host+": "+str(e))
            if d is None: raise ValueError("; ".join(errors))
            c=np.asarray(d["close"],dtype=float)[:-1]
            h=np.asarray(d["high"],dtype=float)[:-1]
            l=np.asarray(d["low"],dtype=float)[:-1]
            v=np.asarray(d.get("vol",[]),dtype=float)[:-1]
            if len(v)!=len(c) or not np.all(np.isfinite(c)) or np.any(c<=0): raise ValueError("Некорректные данные")
            price=float(c[-1])
            def ema(x,n):
                z=float(x[0])
                for q in x[1:]: z+=(float(q)-z)*2/(n+1)
                return z
            def rsi(x):
                z=np.diff(x)[-14:]
                return 100*np.maximum(z,0).sum()/(np.abs(z).sum()+1e-15)
            atr=float(np.mean(np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))[-14:]))
            if atr<=0: raise ValueError("Нет волатильности")
            mac=np.array([ema(c[:i],12)-ema(c[:i],26) for i in range(len(c)-12,len(c)+1)])
            rs=np.array([rsi(c[:i]) for i in range(len(c)-14,len(c)+1)])
            up=h[1:]-h[:-1]; dn=l[:-1]-l[1:]
            dm=np.where((up>dn)&(up>0),up,0)-np.where((dn>up)&(dn>0),dn,0)
            scores={
                "RSI":rs[-1]-50,"MACD":mac[-1]-ema(mac,9),
                "EMA":ema(c,9)-ema(c,21),"Bollinger":price-np.mean(c[-20:]),
                "Stoch RSI":rs[-1]-(rs.max()+rs.min())/2,
                "VWAP":price-np.average(c[-20:],weights=v[-20:]+1e-15),
                "Directional movement":dm[-14:].sum(),
                "ATR breakout":(price-c[-2])/atr,
                "Ichimoku":price-(h[-26:].max()+l[-26:].min())/2,
                "OBV":np.sum(np.sign(np.diff(c)[-10:])*v[-10:]),
                "Volume impulse":np.sum(np.diff(c)[-5:]*v[-5:]),
                "Momentum 2m":price-c[-3],
                "Momentum 5m":price-c[-6],
                "Price action":price-(h[-2]+l[-2])/2,
                "Range position":price-(h[-10:].max()+l[-10:].min())/2,
                "CCI":price-np.mean((h[-20:]+l[-20:]+c[-20:])/3),
                "Williams R":price-(h[-14:].max()+l[-14:].min())/2,
                "Trend slope":np.polyfit(np.arange(8),c[-8:],1)[0],
                "FVG proxy":l[-1]-h[-3] if l[-1]>h[-3] else h[-1]-l[-3] if h[-1]<l[-3] else price-c[-2],
                "Chaikin flow":np.sum(((2*c[-20:]-h[-20:]-l[-20:])/(h[-20:]-l[-20:]+1e-15))*v[-20:])
            }
            # Additional directional hypotheses, all based on closed candles.
            ret=np.diff(np.log(c))
            for n in (3,5,8,13,21):
                scores["EMA slope "+str(n)]=ema(c,n)-ema(c[:-1],n)
                scores["Return acceleration "+str(n)]=np.mean(ret[-n:])-np.mean(ret[-2*n:-n])
                scores["Volume pressure "+str(n)]=np.sum(ret[-n:]*v[-n:])
                scores["Range breakout "+str(n)]=price-(h[-n-1:-1].max()+l[-n-1:-1].min())/2
                scores["Risk adjusted momentum "+str(n)]=np.mean(ret[-n:])/(np.std(ret[-n:])+1e-12)
            scores["Kaufman efficiency"]= (price-c[-11])/(np.abs(np.diff(c[-11:])).sum()+1e-12)
            scores["Volume trend divergence"]=np.mean(ret[-5:]*v[-5:])-np.mean(ret[-10:-5]*v[-10:-5])
            scores["Regression residual"]=price-np.polyval(np.polyfit(np.arange(20),c[-21:-1],1),20)
            # Historical nearest-neighbor patterns, labels strictly in the past.
            features=np.array([ret[i-5:i] for i in range(5,len(ret)-1)])
            labels=np.array([ret[i:i+2].sum() for i in range(5,len(ret)-1)])
            dist=np.sum((features-ret[-5:])**2,axis=1)
            scores["Нострадамус"]=np.mean(labels[np.argsort(dist)[:10]])
            # Mean-reversion hypothesis, not supernatural prediction.
            scores["Ванга"]=(np.mean(c[-12:])-price)/(np.std(c[-12:])+1e-12)
            votes={k:1 if q>0 else -1 if q<0 else 0 for k,q in scores.items()}
            stats=state.setdefault("stats",{})
            now=time.time()
            old=state.get("pending")
            if old and now-old["time"]>=120:
                actual=np.sign(price-old["price"])
                if actual and now-old["time"]<=180:
                    for k,q in old["votes"].items():
                        if q:
                            t=stats.setdefault(k,[0,0]); t[0]+=int(q==actual); t[1]+=1
                    state["total"]=state.get("total",0)+1
                    state["hits"]=state.get("hits",0)+int(old["side"]==actual)
                state.pop("pending",None)
            weights={k:0.5+(stats.get(k,[0,0])[0]+5)/(stats.get(k,[0,0])[1]+10) for k in votes}
            p=sum(votes[k]*weights[k] for k in votes)
            direction=1 if p>0 else -1 if p<0 else (1 if price>=c[-2] else -1)
            if not state.get("pending"): state["pending"]={"time":now,"price":price,"votes":votes,"side":direction}
            state.update(votes=votes,longs=sum(q>0 for q in votes.values()),shorts=sum(q<0 for q in votes.values()),agreement=round(100*sum(weights[k] for k in votes if votes[k]==direction)/sum(weights.values())),accuracy=round(100*state.get("hits",0)/max(1,state.get("total",0)),1))
            lo=price-0.2*atr
            hi=price+0.2*atr
            stop=price-direction*1.5*atr
            worst=hi if direction==1 else lo
            risk=abs(worst-stop)
            state.update(entry_low=format(lo,".7g"),entry_high=format(hi,".7g"),stop=format(stop,".7g"),tp1=format(worst+direction*risk,".7g"),tp2=format(worst+direction*2*risk,".7g"),tp3=format(worst+direction*3*risk,".7g"),atr=np.format_float_positional(atr,precision=8,unique=False,fractional=False,trim="-"),atr_pct=100*atr/price)
            state.update(status="Данные получены",price=price,side="LONG" if direction>0 else "SHORT",updated=time.strftime("%Y-%m-%d %H:%M UTC",time.gmtime()))
        except Exception as e:
            state.update(status="Ошибка источника: "+str(e))
def run():
    while True:
        started=time.monotonic()
        for symbol in symbols:
            scan(symbol)
            time.sleep(1)
        time.sleep(max(1,120-(time.monotonic()-started)))
@app.route("/")
def home():
    return render_template_string("""<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><style>body{background:#101820;color:#eee;font:18px system-ui;padding:20px}section{background:#202d38;padding:18px;border-radius:16px}small{color:#bbb}</style><h2>MEXC QUANT AI V8 · 50 ANALYSTS</h2>{% for symbol,s in states.items() %}<section style="margin-bottom:16px"><p>{{s.status}}</p><h3>{{symbol}}/USDT Futures</h3>{% if s.price and s.status == "Данные получены" %}<p>Последняя закрытая свеча: {{s.price}}</p><h2 style="color:{{ '#49d99a' if s.side == 'LONG' else '#ff7777' }}">{{s.side}}</h2><p>Диапазон входа: <b>{{s.entry_low}} – {{s.entry_high}}</b></p><p style="color:#ff7777">Stop Loss: {{s.stop}}</p><p style="color:#49d99a">Take Profit 1: {{s.tp1}} (1R)<br>Take Profit 2: {{s.tp2}} (2R)<br>Take Profit 3: {{s.tp3}} (3R)</p><p>ATR (14): {{s.atr}} USDT<br>Относительная волатильность: {{ "%.2f"|format(s.atr_pct) }}%</p><small>Расчетные уровни по закрытой свече, не подтвержденные исполнением. Не входить вне диапазона. Комиссии и проскальзывание не учтены.</small><p>Прогноз: 120 секунд · LONG {{s.longs}} / SHORT {{s.shorts}}</p><p>Баланс взвешенных голосов: {{s.agreement}}%</p><details><summary>50 аналитических модулей</summary>{% for name,vote in s.votes.items() %}<p>{{name}}: {{ "LONG" if vote>0 else "SHORT" if vote<0 else "0" }}</p>{% endfor %}</details><p>Проверено: {{s.total|default(0)}} · Верно: {{s.hits|default(0)}} · Точность: {{s.accuracy if s.total else "—"}}{% if s.total %}%{% endif %}</p><small>Последний анализ: <time data-utc="{{s.updated}}">{{s.updated}}</time></small>{% endif %}</section>{% endfor %}<p>Только аналитика. 50 правил по минутным свечам, не независимые ИИ. Проверка примерно каждые 120 секунд. Статистика хранится до перезапуска.</p><script>document.querySelectorAll("time[data-utc]").forEach(e=>{const d=new Date(e.dataset.utc.replace(" UTC","Z").replace(" ","T"));if(!isNaN(d.getTime()))e.textContent=d.toLocaleString("ru-RU",{hour12:false,timeZoneName:"short"});});</script>""",states={k:dict(v) for k,v in states.items()})
threading.Thread(target=run,daemon=True).start()
if __name__=="__main__": app.run(host="0.0.0.0",port=int(os.getenv("PORT","10000")))
