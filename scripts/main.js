(() => {
"use strict";
const d = window.PAPER_DATA, $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const envelope = '<span class="correspondence-mark" role="img" aria-label="Corresponding author" title="Corresponding author">✉</span>';
$("authors").innerHTML = d.authors.map(n=>'<span class="paper-author">'+esc(n)+'<sup>'+esc(d.authorAffiliations[n])+(d.correspondingAuthors.includes(n)?','+envelope:'')+'</sup></span>').join(' ');
$("affiliations").innerHTML = d.affiliations.map(a=>'<span><sup>'+esc(a.id)+'</sup> '+esc(a.name)+'</span>').join(' ');
$("author-notes").textContent = '✉ Corresponding authors: '+d.correspondingAuthors.join(' and ')+'.';
$("abstract").textContent = d.abstract; $("bibtex").textContent = d.bibtex;
function table(headers, rows, highlightLast=false) {
  return '<div class="table-scroll" role="region" aria-label="Results table; scroll horizontally on narrow screens" tabindex="0"><table><thead><tr>'+headers.map(h=>'<th scope="col">'+esc(h)+'</th>').join("")+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(highlightLast&&i===rows.length-1?"ours-row":"")+'">'+r.map((v,j)=>j===0?'<th scope="row">'+esc(v)+'</th>':'<td>'+esc(v)+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
}
function tabs(id, panelId, labels, render, initial=0) {
  const el=$(id), panel=$(panelId);
  el.innerHTML=labels.map((label,i)=>'<button type="button" class="demo-tab" role="tab" id="'+id+'-'+i+'" aria-controls="'+panelId+'" aria-selected="false" tabindex="-1">'+esc(label)+'</button>').join("");
  const buttons=[...el.querySelectorAll("button")];
  function select(i, focus=false) {
    buttons.forEach((b,k)=>{b.setAttribute("aria-selected",String(k===i));b.tabIndex=k===i?0:-1;});
    panel.setAttribute("aria-labelledby",buttons[i].id); render(i); if(focus)buttons[i].focus();
  }
  buttons.forEach((b,i)=>{b.addEventListener("click",()=>select(i));b.addEventListener("keydown",e=>{
    let next;
    if(e.key==="ArrowRight")next=(i+1)%buttons.length; if(e.key==="ArrowLeft")next=(i+buttons.length-1)%buttons.length;
    if(e.key==="Home")next=0; if(e.key==="End")next=buttons.length-1;
    if(next!==undefined){e.preventDefault();select(next,true);}
  });});
  select(initial);
}
const phases=[
{title:"Reasoning-trace generation",badge:"Reasoning vector → reasoning layer",body:"The target model receives the reasoning capability vector at its reasoning-specific layer while generating the intermediate reasoning trace.",formula:"h ← Normalize(h + αᵣ · vᵣ)",tone:"reasoning"},
{title:"Bounding-box prediction",badge:"Grounding vector → grounding layer",body:"During bounding-box generation, the grounding vector is activated at the grounding-specific layer to localize task-relevant visual evidence.",formula:"h ← Normalize(h + αɡ · vɡ)",tone:"grounding"},
{title:"Final-answer generation",badge:"No steering",body:"The final answer is generated without either capability-vector intervention, using the accumulated visual evidence and reasoning context.",formula:"h remains unsteered",tone:"answer"}
];
tabs("phase-tabs","phase-panel",["Reasoning","Grounding","Answer"],i=>{
const p=phases[i];$("phase-panel").innerHTML='<div class="phase-content '+p.tone+'"><div><h4>'+p.title+'</h4><p>'+p.body+'</p></div><div class="phase-equation"><span>'+p.badge+'</span><strong>'+p.formula+'</strong><small>'+(i===2?'No capability vector is injected in this phase.':'Normalize restores the pre-intervention hidden-state norm.')+'</small></div></div>';
});
tabs("model-tabs","model-panel",d.models.map(m=>m.label),i=>{
const m=d.models[i], maxima=d.benchmarks.map((_,j)=>Math.max(...m.rows.map(r=>r[j+1])));
const rows=m.rows.map(r=>'<tr class="'+(r[0]==="Viscot-steer"?"ours-row":"")+'"><th scope="row">'+esc(r[0])+'</th>'+r.slice(1).map((v,j)=>'<td>'+(v===maxima[j]?"<strong>":"")+v.toFixed(2)+(v===maxima[j]?"</strong>":"")+'</td>').join("")+'</tr>').join("");
const base=m.rows[0].slice(1), ours=m.rows[m.rows.length-1].slice(1);
$("model-panel").innerHTML='<h3 class="model-title">'+esc(m.name)+'</h3><div class="table-scroll" role="region" aria-label="'+esc(m.name)+' results; scroll horizontally" tabindex="0"><table><caption>Overall scores (%), DeepEyes-7B as source.</caption><thead><tr><th scope="col">Method</th>'+d.benchmarks.map(b=>'<th scope="col">'+esc(b)+'</th>').join("")+'</tr></thead><tbody>'+rows+'<tr class="delta-row"><th scope="row">Gain over vanilla (pp)</th>'+ours.map((v,j)=>'<td>'+((v-base[j])>=0?"+":"")+(v-base[j]).toFixed(2)+'</td>').join("")+'</tr></tbody></table></div>'+(i===0?'<p class="table-note">Transport and Merge is omitted for this model: DeepEyes-7B is fine-tuned from Qwen2.5-VL-7B, so merging would effectively recover the source.</p>':"");
},1);
tabs("analysis-tabs","analysis-panel",d.analyses.map(a=>a.label),i=>{
const a=d.analyses[i];$("analysis-panel").innerHTML='<div class="analysis-copy"><p class="kicker">'+esc(a.source)+'</p><h3>'+esc(a.title)+'</h3><p>'+esc(a.text)+'</p></div>'+(a.table?table(a.table.headers,a.table.rows,true):'<a class="analysis-image" href="'+a.image+'" target="_blank" rel="noopener"><img loading="lazy" src="'+a.image+'" alt="'+esc(a.alt)+'"></a>');
});
$("copy-bibtex").addEventListener("click",async()=>{
const b=$("copy-bibtex");try{await navigator.clipboard.writeText(d.bibtex);b.textContent="Copied";setTimeout(()=>b.textContent="Copy BibTeX",1800);}catch{const s=window.getSelection(),r=document.createRange();r.selectNodeContents($("bibtex"));s.removeAllRanges();s.addRange(r);b.textContent="Selected — press ⌘C / Ctrl+C";}
});
const toggle=document.querySelector(".nav-toggle"), links=$("nav-links");
function closeMenu(){links.dataset.open="false";toggle.setAttribute("aria-expanded","false");}
toggle.addEventListener("click",()=>{const open=toggle.getAttribute("aria-expanded")!=="true";links.dataset.open=String(open);toggle.setAttribute("aria-expanded",String(open));});
links.addEventListener("click",e=>{if(e.target.closest("a"))closeMenu();});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeMenu();});
const header=document.querySelector(".site-header");
const updateHeader=()=>header.dataset.elevated=String(window.scrollY>10);
window.addEventListener("scroll",updateHeader,{passive:true}); updateHeader();
})();
