(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const portable = document.documentElement.hasAttribute('data-portable');
  const host = portable ? parent : window;
  const posts = JSON.parse($('posts').textContent);
  let zh = false;
  const tr = (en, cn) => zh ? cn : en;
  const attrs = all('[data-zh]').map(node => [node, node.textContent, node.dataset.zh]);
  const labels = all('[data-zh-aria-label]').map(node => [node, node.getAttribute('aria-label'), node.dataset.zhAriaLabel]);
  function text(tag, value, cls) {
    const node = document.createElement(tag);
    node.textContent = value;
    if (cls) node.className = cls;
    return node;
  }
  const menus = ['track', 'case'];
  function expand(which) {
    for (const id of menus) {
      $(id+'Menu').hidden = id !== which;
      $(id+'MenuToggle').setAttribute('aria-expanded', String(id === which));
    }
  }
  function mobile(on) {
    $('top').classList.toggle('expanded', on);
    $('menu').setAttribute('aria-expanded', String(on));
    if (!on) expand(null);
  }
  $('menu').onclick = () => mobile(!$('top').classList.contains('expanded'));
  for (const id of menus) {
    $(id+'MenuToggle').onclick = () => expand($(id+'Menu').hidden ? id : null);
    $(id+'Nav').onkeydown = e => {
      if (!['ArrowDown','ArrowUp'].includes(e.key)) return;
      e.preventDefault();
      expand(id);
      const list = [...$(id+'Menu').querySelectorAll('a')];
      const active = list.indexOf(document.activeElement);
      list[(Math.max(active,-1) + (e.key==='ArrowDown' ? 1 : active<0 ? 0 : -1) + list.length)%list.length].focus();
    };
  }
  document.addEventListener('click', e => {
    if (!e.target.closest('#nav,#menu') || e.target.closest('a')) mobile(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    const which = menus.find(id => !$(id+'Menu').hidden);
    if (which) {
      e.preventDefault(); expand(null); $(which+'MenuToggle').focus();
    } else if ($('top').classList.contains('expanded')) {
      e.preventDefault(); mobile(false); $('menu').focus();
    } else if (portable) {
      parent.directoryHome('overview');
    }
  });
  $('blogLink').href = '#blog';
  $('blogLink').setAttribute('aria-current','page');
  function render() {
    zh = portable ? parent.document.documentElement.lang === 'zh-CN' :
        new URL(host.location.href).searchParams.get('lang') === 'zh';
    document.documentElement.lang = zh ? 'zh-CN' : 'en';
    for (const [node, en, cn] of attrs) node.textContent = tr(en, cn);
    for (const [node, en, cn] of labels) node.setAttribute('aria-label', tr(en, cn));
    $('language').querySelector('span').textContent = tr('中文','English');
    $('language').lang = tr('zh-CN','en');
    $('language').setAttribute('aria-label',tr('切换到中文','Switch to English'));
    for (const a of all('[data-home]')) {
      const home = portable ? new URL(host.location.href) : new URL('index.html',location.href);
      if (zh) home.searchParams.set('lang','zh'); else home.searchParams.delete('lang');
      home.hash = a.dataset.home;
      a.href = home.href;
    }
    const id = host.location.hash.split('/')[1];
    const post = posts.find(p => p.id === id);
    $('mast').hidden = $('index').hidden = !!post;
    $('article').hidden = !post;
    $('empty').hidden = !!posts.length;
    $('entries').replaceChildren();
    $('story').replaceChildren();
    document.title = tr('Blog','博客')+' · RSI-3D';
    for (const record of (post ? [post] : posts)) {
      const lang = (zh && record.zh) || !record.en ? 'zh' : 'en';
      const copy = record[lang];
      const by = text('div','','by');
      by.append(text('time',record.date), post ? '  ·  ' : document.createElement('br'),copy.author);
      if (post) {
        document.title = copy.title + ' · RSI-3D';
        $('story').lang = lang;
        const body = document.createElement('div');
        body.innerHTML = copy.body;
        const last = body.lastElementChild;
        if (last?.matches('p') && last.querySelectorAll('a').length > 1) last.classList.add('articleLinks');
        $('story').append(text('h1',copy.title),by,body);
        document.dispatchEvent(new CustomEvent('articleopen', {detail:{article:post.id, lang, body}}));
      } else {
        const entry = document.createElement('section');
        entry.lang = lang;
        const title = text('h2',''), link = text('a',copy.title);
        link.href = '#blog/'+record.id;
        title.append(link);
        const summary = text('p',''), content = document.createElement('div');
        summary.innerHTML = copy.summary;
        content.append(title,summary);
        entry.append(by,content);
        $('entries').append(entry);
      }
    }
    requestAnimationFrame(draw);
  }
  $('language').onclick = () => {
    if (portable) parent.directoryLanguage(!zh);
    else {
      const url = new URL(location.href);
      if (zh) url.searchParams.delete('lang'); else url.searchParams.set('lang','zh');
      try { history.replaceState(null,'',url.href); }
      catch { location.href = url.href; return; }
    }
    render();
  };
  document.addEventListener('click', e => {
    const a = e.target.closest('a');
    if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button) return;
    if (portable && a.dataset.home) {
      e.preventDefault();
      parent.directoryHome(a.dataset.home);
    } else if (a.getAttribute('href').startsWith('#blog')) {
      e.preventDefault();
      if (host.location.hash!==a.hash) host.history.pushState(null,'',a.hash);
      render(); window.scrollTo(0,0);
    }
  });
  // A point-sampled book. Each leaf curves from the spine toward its outside edge.
  function draw() {
    const canvas = $('pages'), w = canvas.clientWidth, h = canvas.clientHeight;
    if (!(w && h)) return;
    const context = canvas.getContext('2d'), dpr = Math.min(devicePixelRatio,2.5);
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
    const unit = Math.min(w/675,h/320);
    context.setTransform(unit*dpr,0,0,unit*dpr,w*dpr*.52,h*dpr*.54);
    const glow = context.createRadialGradient(0,0,2,0,0,302);
    glow.addColorStop(0,'#163457'); glow.addColorStop(1,'#0a142200');
    context.fillStyle = glow; context.fillRect(-335,-190,670,400);
    let seed = 1284;
    const random = () => ((seed = Math.imul(seed,1664525)+1013904223>>>0) / 4294967296);
    function project(side,leaf,x,y) {
      const a = leaf*(side===-1?1.29:1.02);
      const bend = Math.sin(Math.PI*x)*(.52+.48*leaf);
      const u = side*(x*(201-105*leaf*leaf)+18*bend);
      const v = (y-.5)*270;
      const z = 16*leaf+101*x*Math.sin(a)+46*bend+16*Math.sin(x*3.9)-25*x;
      const scale = 1+v*.0006;
      return [(u*.965-v*.26)*scale,(v*.36+u*.094-z)*scale+22];
    }
    for (const side of [-1,1]) {
      for (const leaf of [0,.055,.12,.22,.40,.68,1]) {
        const accent = leaf===1;
        for(let j=0;j<=35;j++) for(let i=0;i<=60;i++) {
          const edge=!i||!j||i===60||j===35;
          const [x,y] = project(side,leaf,i/60,j/35);
          const r = (edge?1.03:.70)*(.53+random()*.80);
          context.fillStyle = accent && side===1 ? '#ffe0a0' : leaf>=.68?'#c7e0ff':'#6bafff';
          context.globalAlpha = (.28+.72*random())*(edge ? .90 : accent ? .76 : .30);
          context.fillRect(x-r,y-r,2*r,2*r);
        }
        for(const y of [0,1]) {
          context.beginPath();
          for(let i=0;i<=100;i++) context.lineTo(...project(side,leaf,i/100,y));
          context.strokeStyle = accent && side===1 ? '#ffdda2' : '#a9cdff';
          context.globalAlpha = accent?.56:.28;context.lineWidth=.95;context.stroke();
        }
      }
    }
    for(let i=0;i<850;i++) {
      const x=random()*2-1, y=random()*2-1;
      context.fillStyle = i%4 ? '#9dccff' : '#ffe8bc';
      context.globalAlpha = random()*.55*(1-Math.abs(y))*(1-Math.abs(x));
      context.fillRect(x*307,y*154-14,1.5,1.5);
    }
    context.globalAlpha = 1;
  }
  window.updateDirectory = () => {render();window.scrollTo(0,0)};
  if (!portable) window.addEventListener('hashchange',window.updateDirectory);
  new ResizeObserver(draw).observe($('pages'));
  render();
})();
