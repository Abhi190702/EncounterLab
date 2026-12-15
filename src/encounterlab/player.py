"""Local coordinate replay. Only the requested time window enters the page."""

import json

import numpy as np

from .store import require


def replay(rec, k, review):
    require(60 <= k < len(rec.labels), "Frame unavailable")
    sl = slice(k - 60, k + (31 if review else 1))
    poses = np.round(rec.positions[sl], 2)
    points = np.where(np.isfinite(poses), poses, None).tolist()
    payload = json.dumps(dict(p=points, y=rec.labels[sl].tolist(), k=int(k)), allow_nan=False)
    return """<!doctype html><meta charset="utf-8"><style>body{margin:0}*{box-sizing:border-box}</style>
    <section id="el-replay" style="background:#11283b;color:white;border-radius:12px;padding:14px;font:14px system-ui">
    <div style="display:flex;justify-content:space-between;flex-wrap:wrap"><strong style="color:#66ded1">Resident</strong><strong style="color:#ffb369">Intruder</strong><output></output></div>
    <canvas width="1024" height="650" style="width:100%;display:block"></canvas>
    <input aria-label="Pose frame" type="range" min="0" value="60" style="width:100%;accent-color:#5dc8bb"/>
    <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap"><button>Play</button><button>Pause</button><button>Step</button><button>Reset</button><span></span></div>
    <style>#el-replay button{color:#102438;background:white;border:none;padding:6px 15px;border-radius:5px;cursor:pointer}</style>
    <script>(()=>{const data=PAYLOAD,el=document.getElementById("el-replay"),c=el.querySelector("canvas").getContext("2d"),r=el.querySelector("input"),b=el.querySelectorAll("button");
    const names=["Attack","Investigation","Mount","Other"],colors=["#cf6651","#3bb796","#bb8cdb","#54738c"];
    r.max=data.p.length-1;let timer;
    function draw(i){
    r.value=i;c.clearRect(0,0,1024,650);c.fillStyle="#17354c";c.fillRect(0,0,1024,570);
    for(let a=0;a<2;a++){
    const p=data.p[i][a],ok=j=>p[j].every(Number.isFinite);
    c.strokeStyle=c.fillStyle=a?"#ffb369":"#66ded1";c.lineWidth=4;
    for(let [j,h] of [[0,1],[0,2],[1,3],[2,3],[3,4],[3,5],[4,6],[5,6]]){
    if(ok(j)&&ok(h)){c.beginPath();c.moveTo(...p[j]);c.lineTo(...p[h]);c.stroke()}}
    p.forEach((q,j)=>{if(ok(j)){c.beginPath();c.arc(...q,j===0?8:5,0,7);c.fill()}});
    }
    c.fillStyle="#344554";c.fillRect(0,584,1024,19);
    data.y.forEach((v,j)=>{c.fillStyle=colors[v]||"#222";c.fillRect(j*11.25,584,11.4,19)});
    c.fillStyle="#ffbf80";c.fillRect(681,571,3,42);
    c.fillStyle="white";c.fillRect(i*11.25+4,574,4,38);c.font="22px system-ui";
    c.fillText("−2 s",2,638);c.fillText("Cutoff",650,638);c.fillText("+1 s",968,638);
    el.querySelector("output").textContent="Frame "+(data.k+i-60)+"  ·  "+((i-60)/30).toFixed(2)+" s";
    el.querySelector("span").textContent=names[data.y[i]]||"Missing";
    }
    function pause(){clearInterval(timer)}
    function step(){if(+r.value>=+r.max||!el.isConnected)pause();else draw(+r.value+1)}
    b[0].onclick=()=>{pause();if(+r.value>=+r.max)draw(0);timer=setInterval(step,1000/30)};
    b[1].onclick=pause;b[2].onclick=()=>{pause();step()};b[3].onclick=()=>{pause();draw(0)};
    r.oninput=()=>{pause();draw(+r.value)};draw(60)})();</script></section>""".replace(
        "PAYLOAD", payload
    )
