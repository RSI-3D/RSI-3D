(()=>{
'use strict';
const $=id=>document.getElementById(id);
const {areas,contributors,study}=JSON.parse($('registry').textContent);
const entries=areas.flatMap(area=>area.groups.flatMap(group=>group.cases.map(item=>({area,group,item}))));
const names=new Map(contributors.map(p=>[p.id,p]));
const embedded=document.documentElement.hasAttribute('data-portable');
const host=embedded?parent:window;
const url=()=>new URL(host.location.href);
let zh=embedded?parent.document.documentElement.lang==='zh-CN':url().searchParams.get('lang')==='zh';
const tr=(en,cn)=>zh?cn:en;
const local=pair=>pair[+zh];
const stages={results:['Results','已有结果'],open:['Open','开放问题']};
function tag(name,cls='',text=''){
 const e=document.createElement(name);
 if(cls)e.className=cls;
 if(text)e.textContent=text;
 return e;
}
function link(label,href,cls=''){
 const a=tag('a',cls,label);
 a.href=href;
 return a;
}
function arrow(diagonal=false){
 const el=tag('span');
 el.innerHTML='<svg class="arrow" aria-hidden="true" viewBox="0 0 20 20"><path d="'+(diagonal?'M4 16 16 4M5 4h11v11':'M2 10h15m-6-6 6 6-6 6')+'"/></svg>';
 return el.firstChild;
}
function jump(a,diagonal=false){a.append(arrow(diagonal));return a}
function profile(person){return link(person.name,'#contributor/'+person.id,'authorLink')}
function active(a,on){if(on)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')}
function home(a,hash,form,topic='',idea=''){
 const dest=new URL('index.html',host.location.href);
 if(zh)dest.searchParams.set('lang','zh');
 if(form)dest.searchParams.set('draft',form);
 if(topic)dest.searchParams.set('topic',topic);
 if(idea)dest.searchParams.set('idea',idea);
 dest.hash=hash;
 a.href=embedded?url().href.split('#')[0]+'#'+hash:dest.href;
 if(embedded)a.onclick=e=>{
    e.preventDefault();
    parent.directoryHome(hash,form,topic,idea);
 };
 return a;
}
function contribute(topic='',task=false,idea=''){
 const name=task?tr('Propose a task','提出研究任务'):tr('Share a project','分享研究项目');
 return jump(home(tag('a',task?'compact':'signup',name),'contribute',task?'task-proposal':'case-study',topic,idea));
}
function external(label,target){
 const isStudy=target.split('#')[0]==='agentic-gs';
 const dest=new URL(isStudy?study:target,host.location.href);
 if(isStudy){
   if(zh)dest.searchParams.set('lang','zh');
   if(target.includes('#'))dest.hash=target.split('#')[1];
 }
 const a=jump(link(label,dest.href,'jump'),true);
 a.target='_blank';
 a.rel='noopener noreferrer';
 if(isStudy&&embedded&&parent.openLocalStudy){
   const prepare=()=>{a.href=parent.openLocalStudy(zh)+dest.hash};
   a.addEventListener('click',prepare);
   a.addEventListener('auxclick',prepare);
 }
 return a;
}
function badge(item){
 const text=item.community?tr('Community','社区项目'):local(stages[item.stage]);
 return tag('span','stage '+item.stage,text)
}
function topicName(area,group,item){return [area,group,item].filter(Boolean).map(obj=>local(obj.title)).join(' / ')}
function row(area,group,item,selected,back){
 const article=tag('article'),toggle=tag('button','row'),words=tag('span','words');
 article.id='entry-'+item.id;
 words.append(tag('span','name',local(item.title)),tag('span','desc',local(item.summary)));
 toggle.type='button';
 toggle.append(words,badge(item),tag('span','plus'));
 const detail=tag('div','detail');
 detail.id='detail-'+item.id;
 detail.hidden=!selected;
 toggle.setAttribute('aria-expanded',String(selected));
 toggle.setAttribute('aria-controls',detail.id);
 toggle.onclick=()=>navigate(selected?back:'case/'+item.id,true);
 detail.append(tag('p','',local(item.detail)));
 for(const c of item.credits||[]){
   const by=tag('div','credit');
   by.append(creditLine([c.id]),tag('span','',local(c.role)));
   detail.append(by);
 }
 if(item.project)detail.append(external(tr('View results','查看结果'),item.project));
 if(item.stage==='open'){
   const actions=tag('div','credit'),topic=topicName(area,group,item);
   const submit=contribute(topic,false,item.id);
   submit.className='jump';
   actions.append(submit,contribute(topic,true,item.id));
   if(item.baseline){
     const source=external(item.baseline.name,item.baseline.url);
     source.classList.add('sourceLink');
     source.prepend(tag('span','',tr('Code','参考代码')));
     actions.append(source)
   }
   detail.append(actions);
 }
 article.append(toggle);
 if(item.credits){
   const line=creditLine(item.credits.map(c=>c.id));
   line.classList.add('rowBy');line.hidden=selected;
   article.append(line);
 }
 article.append(detail);
 return article;
}
function creditLine(people){
 const line=tag('div','by',tr('Contributed by','贡献者'));
 for(const id of people)line.append(profile(names.get(id)));
 return line;
}
function areaView(area,selected,stage,back){
 const section=$('content'),head=tag('div','sectionHead'),h=tag('h2','',local(area.title));
 if(!section.firstChild)h.id='heading';
 if(area.title[0]===area.title[1])h.lang='en';
 head.append(h);
 if(area.project && stage==='results'){
   const label=area.project==='agentic-gs'?'Agentic GS':tr('Project page','项目主页');
   head.append(external(label,area.project))
 }
 section.append(head);

 for(const group of area.groups){
   const items=group.cases.filter(item=>item.stage===stage);
   if(!items.length)continue;
   const block=tag('div','group'),title=tag('div','channels');
   block.id='topic-'+group.id;
   title.append(tag('h3','',local(group.title)));
   block.append(title);
   for(const item of items)block.append(row(area,group,item,selected===item,back));
   section.append(block);
 }
}
function exportCredits(){
 const rows=[['contributor_id','contributor','affiliation','profile','area','topic','case_id','case','stage','role','project']];
 for(const {area,group,item} of entries){
   for(const credit of item.credits||[]){
     const p=names.get(credit.id);
     const target=item.project||'';
     rows.push([p.id,p.name,p.affiliation?local(p.affiliation):'',p.url||'',local(area.title),local(group.title),item.id,
                local(item.title),local(stages[item.stage]),local(credit.role),target.replace(/^agentic-gs(?=#|$)/,()=>study)]);
   }
 }
 const quote=value=>'"'+String(value).replace(/^\s*[=+\-@]/,"'$&").replaceAll('"','""')+'"';
 const csv='\ufeff'+rows.map(cols=>cols.map(quote).join(',')).join('\r\n')+'\r\n';
 const a=link('',URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'})));
 a.download='RSI-3D-contributors'+tr('','.zh-CN')+'.csv';
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
function contributorView(person){
 const list=person?[person]:contributors;
 for(const [i,p] of list.entries()){
   const block=tag('div','person'),head=tag('div','sectionHead'),h=tag('h2','',p.name);
   if(i===0)h.id='heading';
   if(/^[\x20-\x7E]+$/.test(p.name))h.lang='en';
   head.append(h);
   if(p.url)head.append(external(tr('Profile','个人主页'),p.url));
   block.append(head);
   if(p.affiliation)block.append(tag('p','by',local(p.affiliation)));
   for(const area of areas){
     const records=entries.filter(x=>x.area===area&&x.item.credits?.some(c=>c.id===p.id));
     if(!records.length)continue;
     const title=tag('div','channels'),ul=tag('ul','casesBy');
     title.append(tag('h3','',local(area.title)));
     for(const {item} of records){
       const li=tag('li');
       li.append(jump(link(local(item.title),'#case/'+item.id,'jump')),
                 tag('span','role',local(item.credits.find(c=>c.id===p.id).role)),badge(item));
       ul.append(li);
     }
     block.append(title,ul);
   }
   $('content').append(block);
 }
}
function menu(people,area,group,person,stage,available){
 const topics=$('topics'),select=$('picker'),actions=$('actions');
 for(const el of [topics,select,actions])el.replaceChildren();
 $('filterTitle').textContent=people?tr('Contributors','贡献者'):tr('Research areas','研究方向');
 function add(name,route,on,container=topics,compact=name){
   const a=link(name,'#'+route);
   active(a,on);
   container.append(a);
   if(container===topics)select.add(new Option(compact,route,false,on));
 }
 if(people){
   add(tr('All contributors','全部贡献者'),'contributors',!person);
   for(const p of contributors)add(p.name,'contributor/'+p.id,p===person);
   const download=tag('button','compact',tr('Download credits ↓','下载署名记录 ↓'));
   download.id='downloadCredits';download.onclick=exportCredits;
   actions.append(download);
 }else{
   const projects=stage==='results';
   const root=projects?'projects':'problems';
   const prefix=projects?'project-area/':'area/';
   add(projects?tr('All projects','全部项目'):tr('All problems','全部问题'),root,!area);
   for(const a of available){
     add(local(a.title),prefix+a.id,a===area,topics,local(a.short||a.title));
     if(!projects&&a===area){
       const groups=a.groups.filter(g=>g.cases.some(item=>item.stage===stage));
       if(groups.length<2)continue;
       const branch=tag('div','branch');
       for(const g of groups)add(local(g.title),'group/'+g.id,g===group,branch);
       topics.append(branch);
     }
   }
   const another=home(tag('a','compact',tr('Propose a task','提出研究任务')),'contribute','task-proposal');
   actions.append(contribute(area?local(area.title):''),another);
   select.add(new Option(tr('Propose a task…','提出研究任务…'),'propose'));
 }
 select.onchange=()=>{
   if(select.value==='propose'){
     select.value=topics.querySelector('a[aria-current]')?.hash.slice(1)||select.options[0].value;
     actions.querySelector('a.compact').click()
   }else navigate(select.value)
 };
}
function render(keepPosition=false){
 const [kind,slug]=host.location.hash.slice(1).split('/');
 // Keep earlier shared links useful after the topic names change.
 const id=({'object-relations':'language-grounding','consistent-editing':'texture-seams',
            'consistency':'asset-delivery','spatial-reasoning':'indoor-scenes'})[slug]||slug;
 const match=kind==='case'&&entries.find(e=>e.item.id===id)||kind==='group'&&entries.find(e=>e.group.id===id);
 const stage=kind==='case'&&match?match.item.stage:
   kind==='area'||kind==='problems'||kind==='group'?'open':'results';
 const projects=stage==='results';
 const available=areas.filter(a=>a.groups.some(g=>g.cases.some(item=>item.stage===stage)));
 const filter=kind==='area'||kind==='project-area'?id:
   kind==='group'?match?.area.id:kind==='case'?host.history.state?.filter:null;
 const area=available.find(a=>a.id===filter&&(!match||match.area===a));
 const back=area?(projects?'project-area/':'area/')+area.id:(projects?'projects':'problems');
 const people=kind==='contributors'||kind==='contributor';
 const person=people&&names.get(id);
 const title=tr('Open Research','开放研究');
 const focused=document.activeElement.closest('article')?.id;
 document.documentElement.lang=zh?'zh-CN':'en';
 document.title=(people?tr('Contributors','贡献者'):projects?tr('Research Projects','研究项目'):tr('Open Problems','开放问题'))+' · '+title+' · RSI-3D';
 $('lang').querySelector('span').textContent=tr('中文','English');
 $('lang').lang=tr('zh-CN','en');
 $('lang').setAttribute('aria-label',tr('切换到中文','Switch to English'));
 $('studies').textContent=tr('Research Projects','研究项目');
 $('problems').textContent=tr('Open Problems','开放问题');
 $('authors').textContent=tr('Contributors','贡献者');
 document.querySelector('h1').textContent=title;
 $('lede').textContent=people?tr('Meet the people and teams behind each project.','了解每个项目的贡献者及其分工。'):
   projects?tr('Explore projects that build on experiments by researchers and AI agents.','探索研究者与 AI Agent 在已有实验基础上开展的项目。'):
   tr('Choose a question in 3D reconstruction, understanding or generation to explore with an AI agent.','从三维重建、理解和生成中选择一个问题，与 AI Agent 一起探索。');
 home($('home'),'overview');
 home($('bench'),'bench');
 home($('back'),people?'research-contributors':projects?'research-projects':'open-problems').textContent=tr('← Back to RSI-3D','← 返回 RSI-3D');
 home($('guidelines'),'contribute').textContent=tr('Contribute to RSI-3D →','参与 RSI-3D 研究 →');
 active($('studies'),!people&&projects);active($('problems'),!people&&!projects);active($('authors'),people);
 menu(people,area,match?.group,person,stage,available);
 $('content').replaceChildren();
 if(people)contributorView(person);
 else for(const a of area?[area]:available)areaView(a,kind==='case'?match?.item:null,stage,back);
 if(keepPosition){
   if(focused)$(focused)?.querySelector('button').focus({preventScroll:true});
 }else if(match){
   const target=kind==='case'?$('entry-'+id):$('topic-'+id);
   target?.scrollIntoView({block:kind==='case'?'center':'start'});
 }else window.scrollTo(0,0);
}
function navigate(route,keep=false){
 if(host.location.hash==='#'+route){render(keep);return}
 const current=host.location.hash.slice(1).split('/');
 const filter=keep&&route.startsWith('case/')?
   (current[0]==='group'?entries.find(e=>e.group.id===current[1])?.area.id:
    ['area','project-area'].includes(current[0])?current[1]:null):null;
 host.history.pushState(filter?{filter}:null,'','#'+route);
 render(keep);
}
document.addEventListener('click',ev=>{
 const a=ev.target.closest('a[href^="#"]');
 if(!a||ev.metaKey||ev.ctrlKey||ev.shiftKey||ev.altKey||ev.button)return;
 ev.preventDefault();navigate(a.hash.slice(1));
});
$('lang').onclick=()=>{
 zh=!zh;
 if(embedded)parent.directoryLanguage(zh);
 else{
   const dest=url();
   if(zh)dest.searchParams.set('lang','zh');else dest.searchParams.delete('lang');
   try{history.replaceState(null,'',dest.href)}catch{}
 }
 render(true);
};
if(embedded)window.updateDirectory=()=>{zh=parent.document.documentElement.lang==='zh-CN';render()};
else window.addEventListener('hashchange',()=>render());
render();

// A schematic view of three camera frusta and a sampled surface, drawn at the display scale.
const canvas=$('landscape');
function landscape(){
 const dpr=Math.min(2,devicePixelRatio||1),w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w||!h)return;
 canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
 const ctx=canvas.getContext('2d'),scale=Math.min(w/565,h/190);
 ctx.scale(dpr,dpr);ctx.translate(w/2,h/2);ctx.scale(scale,scale);
 const haze=ctx.createRadialGradient(24,0,5,24,0,218);
 haze.addColorStop(0,'#23477877');haze.addColorStop(1,'#132e5b00');
 ctx.fillStyle=haze;ctx.fillRect(-310,-140,620,280);
 function path(pts,color,width=1){
   ctx.beginPath();
   for(const [x,y] of pts)ctx.lineTo(x,y);
   ctx.lineWidth=width;ctx.strokeStyle=color;ctx.stroke();
 }
 const sight=(x,y,angle,target)=>{
   ctx.save();ctx.translate(x,y);ctx.rotate(angle);
   ctx.setLineDash([3,5]);path([[10,0],[target,0]],'#87b2fa66');ctx.setLineDash([]);
   const rect=[[11,-14],[18,-9],[18,13],[11,9],[11,-14]];
   for(const p of rect.slice(0,4))path([[-11,0],p],'#80aaebc9');
   path(rect,'#b7d4ff',1.3);ctx.fillStyle='#507cc042';ctx.fill();
   ctx.fillStyle='#ffd0ae';ctx.beginPath();ctx.arc(-11,0,2.25,0,Math.PI*2);ctx.fill();
   ctx.restore();
 };
 sight(-211,-45,.33,150);sight(175,-64,2.83,125);sight(216,34,3.3,123);
 for(let j=0;j<46;j++){
   const v=j/45;
   for(let i=0;i<=106;i++){
     const u=i/106;
     const top=(a,b,r,t)=>Math.exp(-(((u-a)/r)**2+((v-b)/t)**2));
     const z=68*top(.53,.46,.135,.245)+31*top(.315,.68,.146,.17)+40*top(.71,.28,.124,.198)
            +10*Math.sin(u*15+v*3)+6*Math.cos(v*11+u*4);
     const x=(u-.5)*377+(v-.5)*120-4,y=26+(v-.5)*92-(u-.5)*33-z;
     const alpha=Math.min(1,Math.sin(u*Math.PI)*1.7)*(.26+.7*Math.sin(v*Math.PI));
     const radius=(.68+z*.004+v*.32)/Math.sqrt(scale);
     ctx.fillStyle=z>60?'#ffbc8c':z>36?'#e0eeff':z>16?'#91c5ff':'#6296eb';ctx.globalAlpha=alpha;
     ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();
   }
 }
}
new ResizeObserver(landscape).observe(canvas);
})();
