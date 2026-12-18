"use strict";
const spectator = !["localhost","127.0.0.1"].includes(location.hostname);
const pieces = ["工","排","连","营","团","旅","师","军","司","雷","炸","旗"];
const names = ["工兵","排长","连长","营长","团长","旅长","师长","军长","司令","地雷","炸弹","军旗"];
const colors = ["#78469a","#b85c21","#216485","#557831"];
let geometry, lastMembers, boards=[], activeBoard=0;
function positionFor(role,state,rotate) {
  const p=state.position, owners=[], kinds=[];
  const point=i=>rotate&&i>=0?geometry.rotations[2][i]:i;
  p.owners.forEach((owner,i)=>{
    const cell=rotate?geometry.rotations[2][i]:i;
    owners[cell]=owner<0?-1:(owner+(rotate?2:0))%4;
    kinds[cell]=p.kinds[i];
  });
  return {role,owners,kinds,step:state.obs_step,setup:p.setup,
    move:p.move?.map(point),
    transitions:(p.transitions||[]).map(([src,dst,advance,both,removed])=>[
      point(src),point(dst),advance,both,rotate?((removed<<2)|(removed>>2))&15:removed]),
    turn:state.obs_turn==null?null:(state.obs_turn+(rotate?2:0))%4,
    members:[role],room:p.room,table:p.table};
}
function alignPeer(peer,base){
  const gap=base.step-peer.step;
  if(gap<0||gap>base.transitions.length)return false;
  for(const [src,dst,advance,both,removed] of base.transitions.slice(base.transitions.length-gap)){
    if(src>=0&&dst>=0){
      if(advance){peer.owners[dst]=peer.owners[src];peer.kinds[dst]=peer.kinds[src]}
      else if(both){peer.owners[dst]=-1;peer.kinds[dst]=-1}
      peer.owners[src]=-1;peer.kinds[src]=-1;
    }
    if(removed)peer.owners.forEach((owner,i)=>{
      if(owner>=0&&(removed&(1<<owner))){peer.owners[i]=-1;peer.kinds[i]=-1}
    });
  }
  return peer.owners.every((v,i)=>v===base.owners[i]);
}
function liveBoards(m) {
  const seats=["a","b"].filter(k=>m[k].position);
  const [a,b]=[m.a,m.b],p=a.position,q=b.position;
  if(!(p&&q&&a.connected&&b.connected&&a.paired&&b.paired&&p.room&&p.table&&p.room===q.room&&p.table===q.table&&p.setup===q.setup))
    return seats.map(k=>positionFor(k,m[k],false));
  const aa=positionFor("a",a,false),bb=positionFor("b",b,true);
  const [base,peer]=bb.step>aa.step?[bb,aa]:[aa,bb];
  const sync=!p.setup&&alignPeer(peer,base);
  if(sync||p.setup)peer.owners.forEach((v,i)=>{
    const own=peer.role==="a"?2:0;
    if(v===own&&peer.kinds[i]>=0&&(base.owners[i]===v||(p.setup&&base.owners[i]<0))){
      base.owners[i]=v;base.kinds[i]=peer.kinds[i];
    }
  });
  base.members=["a","b"];base.lag=!sync&&!p.setup;
  return [base];
}
function paintBoard(){
  const canvas=document.querySelector("#field"),rect=canvas.getBoundingClientRect();
  if(!rect.width||!geometry)return;
  const b=boards[activeBoard],ratio=window.devicePixelRatio||1;
  const size=Math.round(rect.width*ratio);
  if(canvas.width!==size||canvas.height!==size){canvas.width=size;canvas.height=size}
  const c=canvas.getContext("2d");c.setTransform(size/680,0,0,size/680,0,0);
  c.fillStyle="#193e36";c.fillRect(0,0,680,680);
  const pts=geometry.coordinates.map(([x,y])=>[28+39*x,28+39*y]);
  if(b){
    const dual=b.members.length===2, south=dual?"A":b.role.toUpperCase();
    c.textAlign="left";c.textBaseline="middle";
    const seats=[dual?"B 端 · 北":"北方","东方",south+" 端 · 南","西方"];
    const labels=[[30,34],[510,185],[510,645],[30,500]];
    seats.forEach((label,seat)=>{
      const [x,y]=labels[seat];
      c.font="bold 21px system-ui";c.fillStyle=b.turn===seat&&!b.setup?"#ffda76":"#d2dece";
      c.fillText(label,x,y);
      if(b.turn===seat&&!b.setup){c.font="17px system-ui";c.fillText("行棋中",x,y+24)}
    });
  }
  function lines(edges,color,width,dash=[]){
    c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.beginPath();
    for(const [i,j] of edges){c.moveTo(...pts[i]);c.lineTo(...pts[j])}c.stroke();c.setLineDash([]);
  }
  lines(geometry.road_edges,"#769482",2);lines(geometry.rail_edges,"#b4c7b3",5);
  lines(geometry.rail_edges,"#557366",2,[5,4]);
  c.textAlign="center";c.textBaseline="middle";
  for(let i=0;i<pts.length;i++){
    const [x,y]=pts[i],t=geometry.terrain[i],owner=b?.owners[i]??-1;
    c.beginPath();
    if(owner>=0)c.roundRect(x-18,y-15,36,30,5);
    else if(t===1)c.arc(x,y,10,0,2*Math.PI);
    else c.roundRect(x-7,y-6,14,12,t===2?6:2);
    c.fillStyle=owner<0?"#264b40":colors[owner];c.fill();
    c.strokeStyle=owner<0?"#91aa92":"#e0e6cf";c.lineWidth=1.3;c.stroke();
    if(owner>=0&&pieces[b.kinds[i]]){c.fillStyle="#fff";c.font="bold 22px system-ui";c.fillText(pieces[b.kinds[i]],x,y+1)}
  }
  if(b?.move){
    const [[x,y],[u,v]]=b.move.map(i=>pts[i]),dx=u-x,dy=v-y,d=Math.hypot(dx,dy);
    if(d){const nx=dx/d,ny=dy/d,tx=u-12*nx,ty=v-12*ny;
      c.save();c.globalAlpha=.78;c.strokeStyle=c.fillStyle="#ffda76";c.lineWidth=4;c.lineCap="round";
      c.beginPath();c.arc(x,y,6,0,2*Math.PI);c.stroke();
      c.beginPath();c.moveTo(x+7*nx,y+7*ny);c.lineTo(tx,ty);c.stroke();
      c.beginPath();c.moveTo(tx,ty);c.lineTo(tx-11*nx+6*ny,ty-11*ny-6*nx);c.lineTo(tx-11*nx-6*ny,ty-11*ny+6*nx);c.fill();
      c.lineWidth=2;c.beginPath();c.roundRect(u-19,v-16,38,32,6);c.stroke();c.restore()}
  }
}
async function updateBoards(m){
  lastMembers=m;
  if(!geometry){
    const r=await fetch("/api/geometry");if(!r.ok)throw Error("geometry unavailable");
    geometry=await r.json();
  }
  boards=liveBoards(m);activeBoard=Math.min(activeBoard,Math.max(0,boards.length-1));
  showBoard();
}
function showBoard(){
  const b=boards[activeBoard],byId=id=>document.getElementById(id);
  byId("switchboard").hidden=boards.length<2;
  byId("boardTitle").textContent=b?(b.members.length===2?"A × B 搭档":b.role.toUpperCase()+" 端")+" · "+(b.setup?"布阵":("第 "+b.step+" 步")):"等待棋盘";
  const south=b?.members.length===2?"A":b?.role.toUpperCase();
  byId("where").textContent=b?[b.room,b.table&&b.table+" 桌",south+" 在下",b.lag?"两端同步中":null].filter(Boolean).join(" · "):"等待客户端确认盘面";
  if(b&&b.members.some(k=>!lastMembers[k].connected||lastMembers[k].history_interrupted))
    byId("where").textContent+=" · 观测中断，显示最近盘面";
  const box=byId("seatValues");box.replaceChildren();
  for(const role of b?.members||[]){
    const e=lastMembers[role].evaluation, row=document.createElement("div");
    const text=document.createElement("span");text.textContent=role.toUpperCase()+"　"+(e?"胜 "+(100*e.win).toFixed(1)+"% · 和 "+(100*e.draw).toFixed(1)+"% · 负 "+(100*e.loss).toFixed(1)+"%　("+e.ply+" 步)":"等待估值");
    row.append(text);
    const bar=document.createElement("div");bar.className="bar";
    for(const k of ["win","draw","loss"]){const i=document.createElement("i");i.className=k;i.style.width=(e?e[k]*100:0)+"%";bar.append(i)}
    row.append(bar);box.append(row);
  }
  paintBoard();
}
document.querySelector("#switchboard").onclick=()=>{activeBoard=(activeBoard+1)%boards.length;showBoard()};
document.querySelector("#zoom").onclick=e=>{
  const wrap=document.querySelector("#boardScroll"),zoom=wrap.classList.toggle("zoomed");e.currentTarget.textContent=zoom?"全盘":"放大";
  if(zoom)wrap.scrollLeft=(wrap.scrollWidth-wrap.clientWidth)/2;
};
document.querySelector("#field").onclick=e=>{
  if(!geometry||!boards.length)return;
  const r=e.currentTarget.getBoundingClientRect(),x=(e.clientX-r.left)*680/r.width,y=(e.clientY-r.top)*680/r.height;
  const i=geometry.coordinates.findIndex(([a,b])=>Math.abs(x-28-39*a)<19&&Math.abs(y-28-39*b)<17);
  if(i>=0){const b=boards[activeBoard];document.querySelector("#cellInfo").textContent=["北","东","南","西"][b.owners[i]]?["北","东","南","西"][b.owners[i]]+"方 · "+(names[b.kinds[i]]||"暗子"):"空位"}
};
new ResizeObserver(paintBoard).observe(document.querySelector("#field"));
