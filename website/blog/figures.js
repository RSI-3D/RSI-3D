// Markdown keeps a static version for GitHub, printing and fallback.
// Only mount the original website controls when the relevant post is open.
(() => {
  const data = document.getElementById('blogFigures');
  const viewer = document.getElementById('zoomAll');
  const enlarged = viewer.querySelector('img');
  const close = viewer.querySelector('button');
  let media, pending;
  viewer.addEventListener('click', () => viewer.close());
  viewer.addEventListener('close', () => enlarged.removeAttribute('src'));

  function expandImage(figure, image, mobile, lang) {
    if (mobile) {
      const picture = document.createElement('picture');
      const source = document.createElement('source');
      source.media = '(max-width:640px)';
      source.srcset = mobile;
      image.replaceWith(picture);
      picture.append(source, image);
    }
    figure.classList.add('enlarge');
    figure.tabIndex = 0;
    figure.setAttribute('role', 'button');
    figure.setAttribute('aria-label', (lang === 'zh' ? '查看大图，' : 'Enlarge figure. ') + image.alt);
    function show() {
      enlarged.src = image.src;
      enlarged.alt = image.alt;
      close.setAttribute('aria-label', lang === 'zh' ? '关闭' : 'Close');
      viewer.showModal();
      viewer.scrollTo(0, 0);
    }
    figure.onclick = show;
    figure.onkeydown = e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        show();
      }
    };
  }

  function embed(figure, image, key, template, lang) {
    // Each chart uses the same IDs, selectors and styles as its original page.
    const viewport = document.createElement('div');
    const frame = document.createElement('iframe');
    viewport.className = 'embed';
    frame.title = image.alt;
    frame.style.height = '890px';
    frame.allowFullscreen = true;
    frame.setAttribute('scrolling', 'no');
    frame.onload = () => {
      if (!figure.isConnected) return;
      const doc = frame.contentDocument;
      const inner = frame.contentWindow;
      const root = doc?.querySelector('.residualExample,main.wrap,.comparison');
      if (!root) return;
      const target = {cost:'.agentDot', fast:'#scenePlot .datum', light:'#rdPlot [data-method]', garden:'#residualViewer input'}[key];
      function adjust() {
        if (!frame.isConnected || doc.fullscreenElement) return;
        const height = Math.ceil(root.getBoundingClientRect().height) + 2;
        if (height < 120 || !doc.querySelector(target)) return;
        viewport.style.height = height + 'px';
        // The figure's own responsive sizing uses its viewport height.
        // Keep that viewport stable and expose just the chart or table.
        frame.style.height = Math.max(890, height) + 'px';
        figure.classList.add('ready');
      }
      const observer = new ResizeObserver(adjust);
      observer.observe(root);
      inner.addEventListener('pagehide', () => observer.disconnect(), {once:true});
      inner.requestAnimationFrame(() => {
        inner.dispatchEvent(new inner.Event('resize'));
        adjust();
      });
      doc.fonts.ready.then(adjust);
    };
    frame.srcdoc = template.replace('LANGUAGE', lang === 'zh' ? 'zh-CN' : 'en').replace('WHICH', key);
    viewport.append(frame);
    figure.append(viewport);
  }

  document.addEventListener('articleopen', async ({detail:{article, lang, body}}) => {
    media ??= JSON.parse(data.textContent);
    if (article !== media.article) return;
    // Pages loads the chart bundle on first use. Portable builds already have it.
    if (media.url) {
      try {
        pending ??= fetch(media.url).then(response => {
          if (!response.ok) throw new Error('Chart data: HTTP ' + response.status);
          return response.json();
        });
        media = await pending;
      } catch (error) {
        pending = undefined;
        console.warn(error);
        // The article and its illustrations remain usable on a slow connection.
        if (body.isConnected) {
          for (const figure of body.querySelectorAll('figure[data-id]')) {
            expandImage(figure, figure.querySelector('img'), null, lang);
          }
        }
        return;
      }
      if (!body.isConnected) return;
    }
    for (const figure of body.querySelectorAll('figure[data-id]')) {
      const image = figure.querySelector('img');
      const key = figure.dataset.id;
      const panel = media.panels[key];
      if (panel) embed(figure, image, key, media[panel], lang);
      else expandImage(figure, image, media[key+'-'+lang], lang);
    }
  });
})();
