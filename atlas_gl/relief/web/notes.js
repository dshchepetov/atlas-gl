// Dates, short notes and documents lying over the map. Plain HTML, so the text stays sharp.
import{ss,cl,project}from'./shot.js';
const num=(v,lang)=>Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g,lang==='en'?',':lang==='de'?'.':'\u00a0');
const seen=(S,e,t)=>t<e.start||t>e.end?0:(e.start<=.02?1:ss(e.start,e.start+.32,t))*(e.end>=S.seconds-.05?1:1-ss(e.end-.28,e.end,t));
const box=(x,y,css)=>`position:absolute;left:${x.toFixed(2)}px;top:${y.toFixed(2)}px;white-space:pre;${css}`;
export function notes(S,t,url){const[A,B]=S.look.tag,out=[],sheet=`background:linear-gradient(168deg,${A} 0%,${A} 62%,color-mix(in srgb,${A} 88%,${B}) 100%);color:${B};box-shadow:0 .10em .34em rgba(0,0,0,.42),0 .02em .06em rgba(0,0,0,.45),inset 0 0 .5em rgba(120,80,30,.16);`;
  for(const l of S.links){const k=seen(S,l,t);if(!k)continue;const g=l.cut!==undefined?ss(l.cut,l.cut+.6,t)*.24:0,p=ss(l.start,l.start+.7,t),A0=l.pa?project(S,t,l.pa):l.a,B0=l.pb?project(S,t,l.pb):l.b,q=(a)=>[A0[0]+(B0[0]-A0[0])*a,A0[1]+(B0[1]-A0[1])*a],seg=(a,b)=>b>a?`<line x1="${q(a)[0]}" y1="${q(a)[1]}" x2="${q(b)[0]}" y2="${q(b)[1]}"/>`:'';
    out.push(`<svg style="position:absolute;inset:0;opacity:${k}" width="${S.size[0]}" height="${S.size[1]}"><g stroke="${B}" stroke-opacity=".55" stroke-width="9" stroke-linecap="round">${seg(0,Math.min(p,.5-g))}${seg(.5+g,p)}</g><g stroke="${A}" stroke-width="4.5" stroke-linecap="round">${seg(0,Math.min(p,.5-g))}${seg(.5+g,p)}</g></svg>`)}
  for(const n of S.notes){const k=seen(S,n,t);if(!k)continue;const up=(1-k)*.5;
    if(n.kind==='evidence'||n.kind==='portrait'){const w=n.size,h=w*n.k,z=.94+.06*k;out.push(`<div style="${box(n.x-w/2,n.y-h/2,`width:${w}px;opacity:${k};transform:rotate(${n.kind==='evidence'?-1.6:0}deg) scale(${z});filter:drop-shadow(0 ${w*.02}px ${w*.03}px rgba(0,0,0,.5))`)}"><img src="${url(n.image)}" style="width:100%;display:block"/></div>`);continue}
    let x=n.x,y=n.y;if(n.at){[x,y]=project(S,t,n.at)}x+=n.dx||0;y+=n.dy||0;
    let text=n.text;
    if(n.kind==='measure'){const v=n.start<=.02?1:ss(n.start+.1,n.start+.95,t);text=(Number.isInteger(n.value)?num(n.value*v,S.lang):n.text.split('\u00a0')[0])+'\u00a0'+n.unit}
    if(n.kind==='date'){const two=n.next!==undefined,q=two?ss(n.turn-.22,n.turn+.22,t):0,row=(s,o)=>`<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;transform:translateY(${o}em)">${s}</div>`;
      const ticks=n.ticks?`<div style="position:absolute;left:.5em;right:.5em;bottom:.16em;height:.07em;display:flex;gap:.12em">${[...Array(n.ticks)].map((_,i)=>`<i style="flex:1;background:${B};opacity:${(two?(i+1)/n.ticks<=Math.max(q,1/n.ticks):true)?.75:.22}"></i>`).join('')}</div>`:'';
      out.push(`<div style="${box(x,y,`font-size:${n.size}px;line-height:1;transform:translate(-50%,-50%) translateY(${-up}em);opacity:${k};${sheet}padding:.24em .55em .28em;border-radius:.05em`)}"><div style="position:absolute;inset:.10em;border:.022em solid ${B};opacity:.5"></div><div style="position:relative;overflow:hidden;letter-spacing:.03em;height:1em"><span style="visibility:hidden">${two&&n.next.length>n.text.length?n.next:n.text}</span>${row(n.text,-1.2*q)}${two?row(n.next,1.2*(1-q)):''}</div>${ticks}</div>`);continue}
    out.push(`<div style="${box(x,y,`font-size:${n.size}px;line-height:1.05;letter-spacing:.01em;transform:translate(-50%,-50%) translateY(${up}em);opacity:${k};${sheet}padding:.20em .5em .26em;border-radius:.04em;${n.kind==='measure'?`border-bottom:.07em solid ${B};`:''}`)}">${text}</div>`)}
  return out.join('')}
