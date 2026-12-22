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
            # Closed-candle trap proxies; not proof of manipulation.
            upper=h[-21:-1].max()
            lower=l[-21:-1].min()
            bull_trap=bool(h[-1]>upper and price<upper)
            bear_trap=bool(l[-1]<lower and price>lower)
            volume_ratio=float(v[-1]/max(np.mean(v[-21:-1]),1e-15))
            scores["Range breakout 3"]=(-atr if bull_trap else atr if bear_trap else scores["Range breakout 3"])
            scores["Volume trend divergence"]=(-atr if bull_trap and volume_ratio>1.5 else atr if bear_trap and volume_ratio>1.5 else scores["Volume trend divergence"])
            state.update(trap="Bull Trap" if bull_trap and not bear_trap else "Bear Trap" if bear_trap and not bull_trap else "Двусторонний вынос" if bull_trap and bear_trap else "Не обнаружено",volume_ratio=volume_ratio)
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
    return render_template_string("""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><title>QUANT AI V9</title><style>
:root{color-scheme:dark;--bg:#070c16;--panel:#101b2b;--line:#23354b;--muted:#91a5bf;--cyan:#65e7ff;--green:#47e6a0;--red:#ff718a}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top,#142942,var(--bg) 55%);color:#e6efff;font:14px system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:18px}header{padding:18px 0 22px}h1{font-size:clamp(24px,5vw,38px);margin:8px 0;letter-spacing:-1px}h2,h3,p{margin:0}small,.muted{color:var(--muted)}.eyebrow{color:var(--cyan);font-size:11px;letter-spacing:2px;font-weight:700}.summary,.levels,.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.tile{background:#0b1422;border:1px solid var(--line);border-radius:12px;padding:12px;min-width:0}.tile b{display:block;font-size:17px;margin-top:5px;overflow-wrap:anywhere}.tile small{font-size:11px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:14px;margin-top:16px}.panel{background:linear-gradient(145deg,#142235,#0c1523);border:1px solid var(--line);border-radius:18px;padding:16px;box-shadow:0 8px 30px #0004;min-width:0}.head{display:flex;justify-content:space-between;align-items:center;gap:8px}.pill{border:1px solid var(--line);border-radius:30px;padding:5px 9px;font-size:11px}.long{color:var(--green)}.short{color:var(--red)}.signal{font-size:32px;font-weight:800;letter-spacing:1px}.price{font-size:26px;font-variant-numeric:tabular-nums;margin:10px 0}.bar{display:flex;height:9px;border-radius:8px;overflow:hidden;background:#34445a;margin:10px 0}.bar i{display:block;background:var(--green)}.bar em{display:block;background:var(--red)}.split{display:flex;justify-content:space-between;gap:8px;align-items:center}.section{margin-top:16px}.section h3{font-size:11px;letter-spacing:1px;color:var(--muted);margin-bottom:8px}.levels{grid-template-columns:repeat(2,minmax(0,1fr))}.levels .wide{grid-column:1/-1}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}details{margin-top:14px;border-top:1px solid var(--line);padding-top:12px}summary{cursor:pointer;color:var(--cyan)}.analyst{display:flex;justify-content:space-between;gap:8px;padding:7px 0;border-bottom:1px solid #23354b88;font-size:12px}.special{border:1px solid #34506c;background:#101e30;border-radius:10px;padding:10px;margin-top:8px}.foot{margin-top:12px;font-size:11px;line-height:1.5;color:var(--muted)}footer{padding:20px 0;line-height:1.6}.error{overflow-wrap:anywhere;color:#ffb889}button{background:#13283d;color:var(--cyan);border:1px solid #36536d;border-radius:8px;padding:8px 12px;cursor:pointer}nav{display:flex;gap:7px;flex-wrap:wrap;margin-top:14px}a{color:var(--cyan);text-decoration:none}.navlink{border:1px solid var(--line);padding:7px 10px;border-radius:8px;font-size:12px}html{scroll-behavior:smooth}@media(max-width:420px){main{padding:12px}.tile{padding:9px}.tile b{font-size:15px}}
</style><main><header><div class="eyebrow">MEXC FUTURES / ANALYTICS TERMINAL</div><h1>QUANT AI <span style="color:var(--cyan)">V9</span></h1><p class="muted">NEURAL COMMAND CENTER · Аналитика без исполнения ордеров</p><div class="summary section"><div class="tile"><small>Рынки</small><b>{{states|length}}</b></div><div class="tile"><small>Алгоритмы / рынок</small><b>50</b></div><div class="tile"><small>Горизонт</small><b>120 сек</b></div></div><nav>{% for symbol in states %}<a class="navlink" href="#{{symbol}}">{{symbol}}</a>{% endfor %}<button onclick="location.reload()">Обновить</button></nav></header><div class="grid">{% for symbol,s in states.items() %}<article class="panel" id="{{symbol}}"><div class="head"><h2>{{symbol}}<small>/USDT</small></h2><span class="pill">{{'Данные получены' if s.status == 'Данные получены' else 'Нет актуальных данных'}}</span></div>{% if s.price and s.status == "Данные получены" %}<div class="split"><div><div class="price">{{'%.12f'|format(s.price)|trim('0')|trim('.')}}</div><small>Закрытая свеча · USDT</small></div><div class="signal {{s.side|lower}}">{{s.side}}</div></div><div class="section"><div class="split"><span class="long">LONG {{s.longs}}</span><small>Нейтр. {{50-s.longs-s.shorts}}</small><span class="short">SHORT {{s.shorts}}</span></div><div class="bar"><i style="width:{{s.longs*2}}%"></i><em style="width:{{s.shorts*2}}%"></em></div><div class="split"><small>Взвешенное согласие</small><b>{{s.agreement}}%</b></div></div><div class="section"><h3>ТОРГОВЫЕ УРОВНИ</h3><div class="levels"><div class="tile wide"><small>Диапазон входа</small><b>{{s.entry_low}} — {{s.entry_high}}</b></div><div class="tile"><small>STOP LOSS</small><b class="short">{{s.stop}}</b></div><div class="tile"><small>TP 1 · 1R</small><b class="long">{{s.tp1}}</b></div><div class="tile"><small>TP 2 · 2R</small><b class="long">{{s.tp2}}</b></div><div class="tile"><small>TP 3 · 3R</small><b class="long">{{s.tp3}}</b></div></div></div><div class="section"><h3>ВОЛАТИЛЬНОСТЬ И СТАТИСТИКА</h3><div class="metrics"><div class="tile"><small>ATR (14) · USDT</small><b>{{s.atr}}</b></div><div class="tile"><small>ATR / цена</small><b>{{'%.2f'|format(s.atr_pct)}}%</b></div><div class="tile"><small>Проверено / верно</small><b>{{s.total|default(0)}} / {{s.hits|default(0)}}</b></div><div class="tile"><small>Точность направления</small><b>{{s.accuracy|string+'%' if s.total else '—'}}</b></div></div></div><div class="section"><h3>MARKET TRAP DETECTOR · СВЕЧНЫЕ ПРИЗНАКИ</h3><div class="tile"><small>Ложный пробой диапазона 20 свечей</small><b>{{s.trap}}</b><small>Объем / средний объем: {{ "%.2f"|format(s.volume_ratio) }}x</small></div></div><div class="section"><h3>СПЕЦИАЛЬНЫЕ МОДЕЛИ</h3>{% for name in ['Нострадамус','Ванга'] %}{% set vote=s.votes.get(name,0) %}<div class="special split"><div><b>{{name}}</b><br><small>{{'Исторические паттерны' if name=='Нострадамус' else 'Возврат к среднему'}}</small></div><b class="{{'long' if vote>0 else 'short' if vote<0 else 'muted'}}">{{'LONG' if vote>0 else 'SHORT' if vote<0 else '0'}}</b></div>{% endfor %}</div><details><summary>Все 50 аналитиков · рейтинг точности</summary>{% for name,vote in s.votes.items() %}{% set st=s.stats.get(name,[0,0]) %}<div class="analyst"><span>{{name}}</span><span><small>{{('%.0f'|format(100*st[0]/st[1])+'% / '+st[1]|string) if st[1] else 'нет тестов'}}</small> · <b class="{{'long' if vote>0 else 'short'}}">{{'LONG' if vote>0 else 'SHORT' if vote<0 else '0'}}</b></span></div>{% endfor %}</details><div class="foot">Последний анализ: <time data-utc="{{s.updated}}">{{s.updated}}</time><br>Уровни расчетные. Комиссии и проскальзывание не учтены.</div>{% else %}<p class="error section">{{s.status}}</p>{% endif %}</article>{% endfor %}</div><footer class="muted">50 правил по закрытым минутным свечам, не независимые ИИ. Согласие голосов не равно вероятности успеха. Статистика хранится до перезапуска. Обновление страницы каждые 30 секунд; анализ примерно каждые 120 секунд.</footer></main><script>document.querySelectorAll("time[data-utc]").forEach(e=>{const d=new Date(e.dataset.utc.replace(" UTC","Z").replace(" ","T"));if(!isNaN(d.getTime()))e.textContent=d.toLocaleString("ru-RU",{hour12:false,timeZoneName:"short"});});</script></html>""",states={k:dict(v) for k,v in states.items()})
threading.Thread(target=run,daemon=True).start()
if __name__=="__main__": app.run(host="0.0.0.0",port=int(os.getenv("PORT","10000")))
