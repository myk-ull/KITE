(() => {
  const svgNS = 'http://www.w3.org/2000/svg';
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const integer = new Intl.NumberFormat('en-US');
  const percent = value => Math.round(value * 100) + '%';
  const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value));
  const colors = {
    blue: '#1658a8', orange: '#a84915', gray: '#66717a',
    red: '#b83b3b', green: '#087651',
  };

  function svg(parent, tag, attrs, content) {
    const element = document.createElementNS(svgNS, tag);
    for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
    if (content !== undefined) element.textContent = content;
    parent.append(element);
    return element;
  }

  function text(parent, x, y, content, className, attrs = {}) {
    return svg(parent, 'text', { x, y, class: className, ...attrs }, content);
  }

  function lineChart(chart, { xLabel, yLabel, xTicks, yTicks, xMax, series }) {
    const plot = { left: 124, right: 880, top: 79, bottom: 438 };
    const yMin = yTicks[0];
    const yMax = yTicks.at(-1);
    const x = round => plot.left + (round - 1) * (plot.right - plot.left) / (xMax - 1);
    const y = rate => plot.bottom - (rate - yMin) * (plot.bottom - plot.top) / (yMax - yMin);

    text(chart, plot.left, 43, yLabel, 'chart-label');
    for (const tick of yTicks) {
      svg(chart, 'line', {
        x1: plot.left, x2: plot.right, y1: y(tick), y2: y(tick),
        class: tick === yMin ? 'chart-axis' : 'chart-grid',
      });
      text(chart, plot.left - 19, y(tick) + 8, percent(tick), 'chart-tick', { 'text-anchor': 'end' });
    }
    for (const tick of new Set(xTicks.filter(round => round <= xMax))) {
      text(chart, x(tick), plot.bottom + 34, tick, 'chart-tick', { 'text-anchor': 'middle' });
    }
    text(chart, (plot.left + plot.right) / 2, 518, xLabel, 'chart-description', { 'text-anchor': 'middle' });

    for (const { points, label, color, reference } of series) {
      // Null is an unscored round. It breaks the line, while keeping the round on the axis.
      const commands = points.map(([round, rate], index) => {
        if (rate === null) return '';
        const command = index === 0 || points[index - 1][1] === null ? 'M' : 'L';
        return command + x(round).toFixed(2) + ' ' + y(rate).toFixed(2);
      });
      svg(chart, 'path', {
        d: commands.join(' '), stroke: color,
        class: 'chart-path ' + (reference ? 'chart-path--reference' : 'chart-path--draw'),
        ...(reference ? {} : { pathLength: 1 }),
      });

      const [lastRound, lastRate] = points.findLast(([, rate]) => rate !== null);
      const end = svg(chart, 'g', { class: reference ? '' : 'chart-end' });
      if (!reference) {
        svg(end, 'circle', { cx: x(lastRound), cy: y(lastRate), r: 6, fill: color, class: 'chart-point' });
      }
      text(end, x(lastRound) + 17, y(lastRate) + 8, label + ' · ' + percent(lastRate), 'chart-label', { fill: color });
    }
  }

  function renderRateCharts(data) {
    const { before, reach, tag } = data.training;
    const lastLeague = reach.at(-1)[0];
    const lastComparison = Math.max(before.at(-1)[0], lastLeague);
    const lastDesign = data.designs.new.at(-1)[0];
    const chart = name => document.querySelector('[data-chart="' + name + '"]');
    const trainingAxes = { xLabel: 'Training round', yTicks: [0, .2, .4, .6] };
    lineChart(chart('fix'), {
      ...trainingAxes, yLabel: 'Attacker reach rate', xMax: lastComparison, xTicks: [1, 4, 7, 10, lastComparison],
      series: [
        { points: before, label: 'Before the fix', color: colors.red },
        { points: reach, label: 'After the fix', color: colors.green },
      ],
    });
    lineChart(chart('league'), {
      ...trainingAxes, yLabel: 'Share of finished games', xMax: lastLeague, xTicks: [1, 3, 5, lastLeague],
      series: [
        { points: reach, label: 'Attacker reaches', color: colors.blue },
        { points: tag, label: 'Interceptor catches', color: colors.orange },
      ],
    });
    lineChart(chart('designs'), {
      xLabel: 'Design round', yLabel: 'Average attacker reach rate', xMax: lastDesign,
      xTicks: [1, 8, 16, 24, lastDesign], yTicks: [.68, .7, .72, .74, .76, .78],
      series: [
        { points: data.designs.starting, label: 'Starting designs', color: colors.gray, reference: true },
        { points: data.designs.new, label: 'New designs', color: colors.blue },
      ],
    });
  }

  function renderThroughput(chart, speeds) {
    const labels = ['Home GPU · RTX 3090', 'Cloud GPU · 4k / map', 'Cloud GPU · 16k / map', 'Cloud GPU · 32k / map'];
    const approximate = Math.round(speeds.at(-1) / 10000) * 10000;
    const counter = text(chart, 600, 79, '≈' + integer.format(approximate), 'chart-big-number', {
      'data-throughput-counter': approximate, 'text-anchor': 'middle',
    });
    text(chart, 600, 117, 'flight decisions per second', 'chart-description', { 'text-anchor': 'middle' });

    const x = 360;
    speeds.forEach((speed, index) => {
      const y = 154 + index * 87;
      const width = 690 * speed / Math.max(...speeds);
      const last = index === speeds.length - 1;
      const delay = index * 130;
      const value = last ? '≈' + (approximate / 1000) + 'k' : (speed / 1000).toFixed(1) + 'k';
      text(chart, x - 24, y + 31, labels[index], 'chart-label', { 'text-anchor': 'end' });
      svg(chart, 'rect', {
        x, y, width, height: 44, rx: 4, fill: index === 0 ? colors.gray : colors.blue,
        class: 'chart-bar', style: '--duration: 1.35s; --delay: ' + delay + 'ms',
      });
      text(chart, x + width + 17, y + 31, value, 'chart-bar-value chart-bar-value--reveal', {
        style: '--delay: ' + (delay + 1110) + 'ms',
      });
    });
    return counter;
  }

  function renderSurrogate(chart, data) {
    text(chart, 600, 105, '≈' + integer.format(data.speedup) + '× faster', 'chart-big-number', { 'text-anchor': 'middle' });
    text(chart, 600, 160, 'Progress toward one completed aero deck', 'chart-description', { 'text-anchor': 'middle' });
    const rows = [
      { name: 'Physics solver', time: data.physicsSeconds.toFixed(2) + ' s', color: colors.gray, duration: data.physicsSeconds + 's' },
      { name: 'Learned surrogate', time: Math.round(data.aiSeconds * 1000000) + ' μs', color: colors.blue, duration: '1ms' },
    ];
    rows.forEach(({ name, time, color, duration }, index) => {
      const x = 326;
      const y = 228 + index * 115;
      text(chart, x - 26, y + 36, name, 'chart-label', { 'text-anchor': 'end' });
      svg(chart, 'rect', { x, y, width: 635, height: 51, rx: 5, class: 'chart-bar-track' });
      svg(chart, 'rect', {
        x, y, width: 635, height: 51, rx: 5, fill: color, class: 'chart-bar',
        style: '--delay: .18s; --curve: linear; --duration: ' + duration,
      });
      text(chart, 986, y + 36, time, 'chart-bar-value', { fill: color });
    });
  }

  function animateFrames(draw) {
    let start;
    let frame = requestAnimationFrame(function tick(now) {
      start ??= now;
      if (draw(now - start) !== false) frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }

  function animateThroughput(counter) {
    const target = Number(counter.dataset.throughputCounter);
    counter.textContent = '0';
    return animateFrames(elapsed => {
      const progress = clamp(elapsed / 1780);
      const amount = Math.round(target * (1 - Math.pow(1 - progress, 3)));
      counter.textContent = (progress === 1 ? '≈' : '') + integer.format(amount);
      return progress < 1;
    });
  }

  function wingOutline(amount) {
    const span = Math.round(51 + 8 * amount);
    const sweep = Math.round(7 + 4 * amount);
    return 'M0 -31 Q7 -32 10 -12 L' + span + ' ' + sweep +
      ' L' + (span - 2) + ' ' + (sweep + 17) + ' L8 15 L0 23 L-8 15 L' +
      (2 - span) + ' ' + (sweep + 17) + ' L' + (-span) + ' ' + sweep + ' L-10 -12 Q-7 -32 0 -31Z';
  }

  function prepareLoop(diagram) {
    const starts = [0, 1900, 3800, 6500, 9700, 11900];
    const duration = 14700;
    const resampleArrival = 9000;
    const logArrival = 14200;
    const stageNodes = [...diagram.querySelectorAll('[data-stage]')];
    const particles = diagram.querySelector('.loop-particles');
    const roundLabel = diagram.querySelector('[data-loop-round]');
    const gameLabel = diagram.querySelector('[data-loop-games]');
    const wing = diagram.querySelector('.loop-wing');
    const edges = [
      ['sample', 1110, starts[1]],
      ['build', 3070, starts[2]],
      ['play', 5580, starts[3]],
      ['resample', 7030, resampleArrival],
      ['select', 8800, starts[4]],
      ['fly', 11090, starts[5]],
      ['logs', 12990, logArrival],
    ].map(([name, begin, end]) => {
      const path = diagram.querySelector('[data-flow="' + name + '"]');
      const className = path.classList.contains('loop-validation') ? 'loop-particle loop-validation' : 'loop-particle';
      const trail = [5, 3.8, 2.8].map(r => svg(particles, 'circle', { r, opacity: 0, class: className }));
      return { path, begin, end, trail, length: path.getTotalLength() };
    });

    function draw(elapsed, stage) {
      const round = Math.floor(elapsed / duration);
      const time = elapsed % duration;
      const currentStage = starts.findLastIndex(start => start <= time);
      const stageChanged = currentStage !== stage;
      if (stageChanged) stageNodes.forEach((node, index) => node.classList.toggle('is-active', index === currentStage));
      const resampled = time >= resampleArrival;
      stageNodes[0].classList.toggle('has-feedback', resampled && time < starts[4]);
      stageNodes[2].classList.toggle('has-feedback', time >= logArrival);
      const gamesThisRound = Math.floor(24000 * clamp((time - starts[2]) / (starts[3] - starts[2])));
      const nextWing = clamp((time - 8700) / 750);
      const shape = (round % 2 === 0 ? nextWing : 1 - nextWing);
      roundLabel.textContent = String(round + (resampled ? 2 : 1)).padStart(2, '0');
      gameLabel.textContent = integer.format(round * 24000 + gamesThisRound);
      wing.setAttribute('d', wingOutline(shape));

      for (const { path, length, begin, end, trail } of edges) {
        trail.forEach((dot, index) => {
          const progress = (time - begin - index * 85) / (end - begin - 2 * 85);
          const visible = progress > 0 && progress < 1;
          dot.setAttribute('opacity', visible ? 1 - index * .24 : 0);
          if (visible) {
            const point = path.getPointAtLength(progress * length);
            dot.setAttribute('transform', 'translate(' + point.x + ' ' + point.y + ')');
          }
        });
      }
      return currentStage;
    }

    return () => {
      let stage = draw(0, -1);
      return animateFrames(elapsed => { stage = draw(elapsed, stage); });
    };
  }

  const data = pitchChartData;
  renderRateCharts(data);
  const throughput = renderThroughput(document.querySelector('[data-chart="speed"]'), data.throughput);
  renderSurrogate(document.querySelector('[data-chart="surrogate"]'), data.surrogate);
  const animateLoop = prepareLoop(document.querySelector('.loop-diagram'));

  let activeSlide;
  let stopAnimation;
  document.addEventListener('slideshown', event => {
    const slide = event.target;
    if (slide === activeSlide) return;
    activeSlide?.classList.remove('motion-running');
    activeSlide?.querySelector('video')?.pause();
    stopAnimation?.();
    stopAnimation = undefined;
    activeSlide = slide;

    const video = slide.querySelector('video[autoplay]');
    if (video) {
      video.currentTime = 0;
      video.play().catch(() => {});
    }
    if (reduceMotion.matches) return;

    slide.classList.add('motion-running');
    if (slide.id === 'slide-8') stopAnimation = animateLoop();
    if (slide.id === 'fig-speed') stopAnimation = animateThroughput(throughput);
  });
})();
