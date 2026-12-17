/* Riconoscimento foto + voci di default per Allegato 19 (si carica DOPO lo script dell'app) */
(function(){
const g=id=>document.getElementById(id);
const TFJS="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
const MNET="https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js";
const SEEDV="v1";
const TIPI={
 aerea:{n:"Aerea (senza scavo)",v:[["M5.02.050",1]]},
 basolato:{n:"Scavo con basolato",v:[["M5.02.020",1],["M6.02.010",1],["M2.01.160",1],["M10.04.040",4],["M10.05.050",4]]},
 asfalto:{n:"Scavo con asfalto",v:[["M5.02.020",1],["M6.02.010",1],["M2.01.160",1],["M10.02.130",12]]}
};
let tipo=null,manual=false,net=null,starting=null,EX=[],sig="",busy=false,again=false,tm=0;
const EMB=new WeakMap();

/* ---------- interfaccia ---------- */
const st=document.createElement("style");
st.textContent=".ti{display:grid;gap:8px}.ti button{padding:12px;font-size:16px;text-align:left}.ti button.on{background:var(--ac);color:var(--ac2);border-color:var(--ac);font-weight:600}#ria{font-size:13px;color:var(--mu);min-height:18px;margin-top:8px}";
document.head.appendChild(st);
const sec=document.createElement("section");
sec.innerHTML='<h2>Tipo intervento</h2><div class="ti"></div><div id="ria"></div>';
const secs=document.querySelectorAll("main section");
secs[1].parentNode.insertBefore(sec,secs[1]);
Object.keys(TIPI).forEach(k=>{const b=document.createElement("button");b.type="button";b.textContent=TIPI[k].n;b.dataset.k=k;
 b.onclick=()=>{manual=true;applyTipo(k);setSt("Tipo scelto a mano.")};sec.querySelector(".ti").appendChild(b)});
const box=document.createElement("section");
box.innerHTML='<h2>Riconoscimento foto</h2><div id="riaN" style="font-size:13px;color:var(--mu)"></div><div class="g2" style="margin-top:8px"><button type="button" id="riaE">Esporta dati</button><button type="button" id="riaI">Importa dati</button></div><button type="button" id="riaR" style="margin-top:8px;width:100%">Azzera quanto imparato</button><input type="file" id="riaF" accept="application/json" hidden>';
document.querySelector("main").appendChild(box);
function setSt(t){g("ria").textContent=t}
function upd(){const s=EX.filter(x=>x.seed).length;g("riaN").textContent="Esempi di partenza: "+s+" · imparati da te: "+(EX.length-s)}
function markBtns(){sec.querySelectorAll(".ti button").forEach(b=>b.classList.toggle("on",b.dataset.k===tipo))}

/* ---------- voci di default ---------- */
function applyTipo(k){
 const dk=new Set();Object.values(TIPI).forEach(t=>t.v.forEach(x=>dk.add(x[0])));
 const extra=rows.filter(r=>r.c&&!dk.has(r.c));
 const nr=TIPI[k].v.map(([c,q])=>({c,d:(cat[c]||["",""])[0],u:(cat[c]||["","cad"])[1],q:String(q)}));
 rows.length=0;nr.concat(extra).forEach(r=>rows.push(r));
 drawRows();tipo=k;markBtns();
}

/* ---------- archivio locale (IndexedDB) ---------- */
const DB=()=>new Promise((ok,ko)=>{const r=indexedDB.open("alleg19-ria",1);r.onupgradeneeded=()=>{r.result.createObjectStore("ex",{autoIncrement:true});r.result.createObjectStore("meta")};r.onsuccess=()=>ok(r.result);r.onerror=()=>ko(r.error)});
function tx(store,mode,fn){return DB().then(db=>new Promise((ok,ko)=>{const t=db.transaction(store,mode),o=fn(t.objectStore(store));t.oncomplete=()=>ok(o&&o.result);t.onerror=()=>ko(t.error)}))}
async function saveAll(){try{await tx("ex","readwrite",s=>{s.clear();EX.forEach(x=>s.add(x))})}catch(e){}}

/* ---------- modello ---------- */
const L=u=>new Promise((ok,ko)=>{const s=document.createElement("script");s.src=u;s.onload=ok;s.onerror=()=>ko(new Error(u));document.head.appendChild(s)});
const img=src=>new Promise((ok,ko)=>{const i=new Image();i.onload=()=>ok(i);i.onerror=ko;i.src=src});
async function emb(src){
 const im=await img(src),c=document.createElement("canvas");c.width=c.height=224;
 c.getContext("2d").drawImage(im,0,0,224,224);
 const t=tf.tidy(()=>net.infer(c,true).flatten()),a=await t.data();t.dispose();
 let n=0;for(const x of a)n+=x*x;n=Math.sqrt(n)||1;
 return Float32Array.from(a,x=>x/n);
}
function ready(){return starting||(starting=(async()=>{
 if(!window.tf)await L(TFJS);
 if(!window.mobilenet)await L(MNET);
 net=await mobilenet.load({version:2,alpha:1.0});
 await seed();upd();
})().catch(e=>{starting=null;throw e}))}
async function seed(){
 try{EX=(await tx("ex","readonly",s=>s.getAll()))||[]}catch(e){EX=[]}
 let sv=null;try{sv=await tx("meta","readonly",s=>s.get("seed"))}catch(e){}
 if(sv===SEEDV&&EX.some(x=>x.seed))return;
 let data;
 try{data=await (await fetch("esempi.json",{cache:"no-cache"})).json()}
 catch(e){setSt("Esempi di partenza non trovati (esempi.json): imparo solo dalle tue pratiche.");return}
 const keep=EX.filter(x=>!x.seed),add=[];
 for(let i=0;i<data.length;i++){setSt("Preparo gli esempi "+(i+1)+"/"+data.length+"…");add.push({t:data[i].t,seed:true,v:await emb(data[i].d)})}
 EX=keep.concat(add);await saveAll();
 try{await tx("meta","readwrite",s=>s.put(SEEDV,"seed"))}catch(e){}
}

/* ---------- classificazione ---------- */
function dot(a,b){let d=0;for(let i=0;i<a.length;i++)d+=a[i]*b[i];return d}
function probs(v){
 const T=0.05,cl=Object.keys(TIPI),sc={},e={};let z=0;
 cl.forEach(c=>{const s=EX.filter(x=>x.t===c).map(x=>dot(v,x.v)).sort((a,b)=>b-a).slice(0,3);sc[c]=s.length?s.reduce((a,b)=>a+b,0)/s.length:-1});
 const m=Math.max(...cl.map(c=>sc[c]));
 cl.forEach(c=>{e[c]=Math.exp((sc[c]-m)/T);z+=e[c]});
 cl.forEach(c=>e[c]/=z);return e;
}
function decide(P){
 const sc=P.filter(p=>p.basolato+p.asfalto>0.6).length;
 if(sc<Math.min(2,P.length))return{k:"aerea",unsure:false};
 const sp=P.filter(p=>p.basolato+p.asfalto>0.5),d=sp.reduce((a,p)=>a+(p.asfalto-p.basolato),0)/sp.length;
 return{k:d>=0?"asfalto":"basolato",unsure:Math.abs(d)<0.15};
}
async function run(force){
 if(!photos.length){setSt("");return}
 const s=photos.map(p=>p.u.length+":"+p.u.slice(-40)).join("|");
 if(s===sig&&!force)return;
 if(busy){again=true;return}
 busy=true;sig=s;
 try{
  setSt("Riconoscimento foto in corso…");
  try{await ready()}catch(e){setSt("Riconoscimento non disponibile (serve internet la prima volta). Scegli il tipo a mano.");return}
  if(EX.length<5){setSt("Mancano gli esempi di partenza: scegli il tipo a mano.");return}
  const P=[];
  for(const p of photos){let v=EMB.get(p);if(!v){v=await emb(p.u);EMB.set(p,v)}P.push(probs(v))}
  const r=decide(P);
  if(!manual||force){manual=false;applyTipo(r.k)}
  setSt((manual?"Suggerito dalle foto: ":"Riconosciuto: ")+TIPI[r.k].n+(r.unsure?" (incerto tra asfalto e basolato)":"")+". Controlla le voci.");
 }catch(e){setSt("Errore nel riconoscimento: scegli il tipo a mano.")}
 finally{busy=false;if(again){again=false;run(false)}}
}
const _dp=drawPh;
drawPh=function(){_dp.apply(this,arguments);clearTimeout(tm);tm=setTimeout(()=>run(false),500)};

/* ---------- apprendimento alla generazione del PDF ---------- */
g("go").addEventListener("click",async()=>{
 if(!tipo||!photos.length||!net)return;
 try{
  let n=0;
  for(const p of photos){
   const v=EMB.get(p)||await emb(p.u);EMB.set(p,v);
   if(EX.some(x=>!x.seed&&x.t===tipo&&dot(x.v,v)>0.995))continue;
   const o={t:tipo,seed:false,v};EX.push(o);n++;
   try{await tx("ex","readwrite",s=>s.add(o))}catch(e){}
  }
  if(n)setSt("Imparato: "+n+" foto come «"+TIPI[tipo].n+"».");
  upd();
 }catch(e){}
});

/* ---------- esporta / importa / azzera ---------- */
g("riaE").onclick=async()=>{
 try{await ready()}catch(e){}
 const out=EX.filter(x=>!x.seed).map(x=>({t:x.t,v:Array.from(x.v,n=>+n.toFixed(4))}));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({ver:1,ex:out})],{type:"application/json"}));
 a.download="dati_appresi.json";document.body.appendChild(a);a.click();a.remove();
};
g("riaI").onclick=()=>g("riaF").click();
g("riaF").onchange=async e=>{
 const f=e.target.files[0];e.target.value="";if(!f)return;
 try{
  await ready();
  const j=JSON.parse(await f.text());let n=0;
  (j.ex||[]).forEach(x=>{if(TIPI[x.t]&&Array.isArray(x.v)&&x.v.length>100){EX.push({t:x.t,seed:false,v:Float32Array.from(x.v)});n++}});
  await saveAll();upd();setSt("Importati "+n+" esempi.");
 }catch(err){setSt("File non valido o modello non pronto.")}
};
g("riaR").onclick=async()=>{
 if(!confirm("Cancello quanto imparato da te? Gli esempi di partenza restano."))return;
 try{await ready()}catch(e){}
 EX=EX.filter(x=>x.seed);await saveAll();upd();setSt("Dati imparati azzerati.");
};

upd();
setTimeout(()=>ready().then(()=>{if(photos.length){sig="";run(false)}else setSt("")}).catch(()=>{}),2000);
})();
