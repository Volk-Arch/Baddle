(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const {facts:f,labels,rows:r,ids,images} = JSON.parse(el('record').textContent);
  const reciprocal = f.control==='reciprocal-mm';
  const dual = f.arms===2;
  const ev = reciprocal ? null : f.evaluation;
  const updates = reciprocal ? 'Коррекции MM' : 'Подкрепления';
  const nfr = f.frames, last = r[nfr-1], events = f.highlights;
  const fmt = x => x.toLocaleString('ru-RU',{maximumFractionDigits:1});
  const precise = x => x===null?'—':x.toLocaleString('ru-RU',{maximumFractionDigits:4});
  const pad = x => String(Math.floor(x)).padStart(2,'0');
  const time = t => [t/3600,t/60%60,t%60].map(pad).join(':');
  const text = (id,str) => el(id).textContent = str;
  const create = (name,parent,str) => {
    const node = document.createElement(name);
    if (str!==undefined) node.textContent=str;
    parent.append(node);
    return node;
  };
  const camNames = ['REWIND  /  01','REWIND  /  02','ЛЕВЫЙ ГЛАЗ'];
  const joints = ['Сдвиг','Высота','Вылет','Сжатие'];
  const ports = ['Ход','Поворот','Взгляд','Наклон',...joints,...(dual?joints:[])];
  const hand = {right:'Правая рука',left:'Левая рука'};
  const pct = v => Math.round(v*100)+'%';
  const mint='#7de0c5',gold='#fac079',coral='#ff8e7b';
  const controls = [...el('cams').children];
  let setpoint=false;
  const modes=reciprocal?['Средний выход','Уставка'].map((name,i)=>{
    const button=create('button',el('signals'),name);
    button.onclick=()=>{setpoint=i===1;show(frame);};
    return button;
  }):[];
  if(reciprocal)el('signals').className='tabs';
  const motors=el('motors'), gauges=[], sensors=[];
  function gauge(i){
    const row=create('div',motors,ports[i]);
    row.className='motor';
    gauges[i]=create('em',create('i',row));
  }
  if(dual){
    motors.classList.add('dual');
    for(let i=0;i<4;i++)gauge(i);
    for(const label of Object.values(hand))create('b',motors,label);
    for(let i=4;i<8;i++){gauge(i);gauge(i+4);}
    sensors.push(create('small',motors),create('small',motors));
  }else ports.forEach((_,i)=>gauge(i));
  let view=0, frame=1, raw=null, previousURL='', player=null, speed=10, clipStop=0;
  const map=el('map'), ctx=map.getContext('2d'), W=map.width,H=map.height;
  const bounds=r.reduce((b,row)=>[Math.min(b[0],row[6]),Math.max(b[1],row[6]),
      Math.min(b[2],row[7]),Math.max(b[3],row[7])],[r[0][6]-4,r[0][6]+4,r[0][7]-4.2,r[0][7]+4.2]);
  const scale=Math.min((W-60)/(bounds[1]-bounds[0]),(H-62)/(bounds[3]-bounds[2]));
  const X=x=>W/2+scale*(x-(bounds[1]+bounds[0])*.5);
  const Y=z=>H/2+scale*(z-(bounds[2]+bounds[3])*.5);
  const track=r.map(row=>[X(row[6]),Y(row[7])]);
  const disk=(x,y,radius,color)=>{
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();
  };
  function draw(n){
    ctx.fillStyle='#0a1920';ctx.fillRect(0,0,W,H);
    ctx.strokeStyle='#17303a';ctx.lineWidth=1;
    const u=scale>22?1:5;
    for(let x=-50;x<=50;x+=u){
      ctx.beginPath();ctx.moveTo(X(x),0);ctx.lineTo(X(x),H);ctx.moveTo(0,Y(x));ctx.lineTo(W,Y(x));ctx.stroke();
    }
    const rect=(x,y,w,h,label)=>{
      const a=X(x-w/2),b=Y(y-h/2);
      ctx.strokeStyle='#55737d';ctx.lineWidth=2;ctx.strokeRect(a,b,w*scale,h*scale);
      ctx.fillStyle='#9fb9bd';ctx.font='19px Segoe UI, sans-serif';ctx.fillText(label,a+6,b+19);
    };
    rect(0,0,7.1,6.4,'Дом');rect(6.85,.8,4.84,6.34,'Гараж');
    rect(-23,0,9,7,'Библиотека');rect(-23,-25,10,8,'Лаборатория');
    rect(-23,22,8.3,7,'Школа');rect(2,24.3,7.88,6.2,'Мастерская');rect(25,22,13,14.8,'Парк');
    ctx.strokeStyle='#358f86';ctx.lineWidth=2;
    ctx.beginPath();ctx.moveTo(...track[0]);
    for(let i=1;i<n;i++)ctx.lineTo(...track[i]);
    ctx.stroke();ctx.beginPath();ctx.lineWidth=3;ctx.strokeStyle=mint;
    const from=Math.max(0,n-90);ctx.moveTo(...track[from]);
    for(let i=from+1;i<n;i++)ctx.lineTo(...track[i]);
    ctx.stroke();
    disk(...track[0],6,'white');
    for(const ep of f.episodes)if(ep.start<=n)disk(...track[ep.start-1],5,gold);
    const [x,y]=track[n-1];
    ctx.save();ctx.translate(x,y);ctx.rotate(-r[n-1][8]);
    disk(0,0,18,'#7de0c533');disk(0,0,9,'#081921');
    ctx.beginPath();ctx.moveTo(0,-19);ctx.lineTo(11,10);ctx.lineTo(0,6);ctx.lineTo(-11,10);ctx.closePath();
    ctx.fillStyle=mint;ctx.fill();ctx.restore();
    text('place','белый · старт   /   жёлтый · захват');
  }
  function strip(){
    const bar=el('strip'),g=bar.getContext('2d'),w=bar.width;
    for(let i=0;i<nfr;i++){
      const x=i/nfr*w,row=r[i];
      if(row[10]>0){g.fillStyle=mint;g.fillRect(x,2,3,dual?9:19);}
      if(dual && row[32].left_touch>0){g.fillStyle=mint;g.fillRect(x,12,3,9);}
      if(row[11]>.05){g.fillStyle=coral;g.fillRect(x,25,3,19);}
      if(row[19]>=0){g.fillStyle=gold;g.fillRect(x,48,6,dual?9:20);}
      if(dual && row[32].left_held>=0){g.fillStyle=gold;g.fillRect(x,59,6,9);}
    }
  }
  function lower(n){
    let a=0,b=ids.length-1;
    while(a<b){const mid=(a+b)>>1;if(ids[mid]<n)a=mid+1;else b=mid;}
    return a;
  }
  function photo(){
    if(raw){
      const d=r[frame-1],start=d[1]+d.slice(2,2+view).reduce((a,b)=>a+b,0);
      const url=URL.createObjectURL(raw.slice(start,start+d[2+view],'image/jpeg'));
      el('photo').src=url;
      if(previousURL)URL.revokeObjectURL(previousURL);
      previousURL=url;
    }else{
      el('photo').src='data:image/jpeg;base64,'+images[frame][view];
    }
  }
  function show(n){
    n=Math.min(nfr,Math.max(1,n));
    if(!raw)n=ids[lower(n)];
    frame=n;el('seek').value=n;
    const row=r[n-1], active=f.episodes.filter(e=>e.start<=n && e.last>=n);
    photo();draw(n);
    text('zone',labels[row[5]]||row[5]);text('badge',camNames[view]+'    /    #'+n);
    const holding=active.map(e=>(dual?hand[e.hand]:'Захват')+' · '+e.name).join('   /   ');
    const contact=row[10]>0 || (dual && row[32].left_touch>0);
    text('tag',holding || (row[11]>.05?'Удар':contact?'Контакт':''));
    text('time',time(row[0]));text('sim',time(reciprocal?row[29]:n/10));text('hour',pad(row[9])+':'+pad(row[9]*60%60));
    text('number',fmt(n));text('length',fmt(row[12])+' м');
    if(dual){
      const arm=row[32];
      const reading=(grip,touch)=>'Сжатие '+pct(grip)+'\nКасание '+pct(touch);
      sensors[0].textContent=reading(arm.grip,row[10]);
      sensors[1].textContent=reading(arm.left_grip,arm.left_touch);
    }
    text('held',(dual?'':'Давление '+pct(row[10])+'   ·   ')+updates+' '+fmt(row[14]));
    if(reciprocal){
      modes.forEach((button,i)=>button.setAttribute('aria-pressed',String(setpoint===(i===1))));
      const p=row[16];
      const readings=['Изменение','Прогноз','Ошибка','Погашено','Остаток','Не подтвердилось'];
      text('prediction',p?p.map((v,i)=>readings[i]+' '+precise(v)).join(' · '):'Нет пары для сравнения');
    }
    const values=setpoint?row[31]:row.slice(21,29).concat(dual?row[32].left_motors:[]);
    gauges.forEach((node,i)=>{
      const v=values[i];
      node.style.width=Math.abs(v)*50+'%';node.style.left=(v<0?50+v*50:50)+'%';
      node.style.backgroundColor=v<0?gold:mint;
      const prefix=dual && i>=4?(i<8?hand.right:hand.left)+' · ':'';
      node.parentElement.parentElement.title=prefix+ports[i]+' '+v.toFixed(3);
    });
    const id=events.findLastIndex(e=>e[0]<=frame);
    [...el('moments').children].forEach((b,i)=>b.classList.toggle('active',i===id));
  }
  function stop(){
    clearInterval(player);player=null;clipStop=0;text('play','▶');
  }
  function advance(by){
    const to=raw?frame+by:ids[Math.min(ids.length-1,Math.max(0,lower(frame)+by))];
    if(to>nfr||to<1||to===frame)return stop();
    show(to);
    if(clipStop && frame>=clipStop)stop();
  }
  function play(to=0){
    if(frame>=nfr)show(1);
    clipStop=to;player=setInterval(()=>advance(1),1000/speed);text('play','Ⅱ');
  }
  function seek(n){stop();show(n);}
  function camera(v){
    view=v;
    controls.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===v)));
    show(frame);
  }
  el('play').onclick=()=>player?stop():play();
  el('speed').onclick=()=>{
    speed=({5:10,10:20,20:5})[speed];text('speed',speed+' к/с');
    if(player){const end=clipStop;stop();play(end);}
  };
  el('back').onclick=()=>{stop();advance(-1);};
  el('next').onclick=()=>{stop();advance(1);};
  el('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():el('viewer').requestFullscreen();
  el('seek').max=nfr;
  el('seek').oninput=e=>seek(Number(e.target.value));
  controls.forEach((b,i)=>b.onclick=()=>camera(i));
  document.addEventListener('keydown',e=>{
    if(e.target.matches('input,button,summary'))return;
    if(e.code==='Space'){e.preventDefault();el('play').click();}
    if(e.key==='ArrowLeft')el('back').click();
    if(e.key==='ArrowRight')el('next').click();
    if(['1','2','3'].includes(e.key))camera(Number(e.key)-1);
  });
  events.forEach(([n,label,hint,weight])=>{
    const b=create('button',el('moments'));
    create('time',b,time(r[n-1][0]));create('b',b,label);create('small',b,hint);
    b.onclick=()=>{
      seek(n-(weight>=3?12:4));
      if(n===nfr)seek(n);
      else{
        const starts=f.episodes.filter(e=>e.start===n);
        play(Math.min(nfr,starts.length?Math.max(...starts.map(e=>e.last))+10:n+(weight>=3?28:6)));
      }
      if(el('viewer').getBoundingClientRect().top<0)el('viewer').scrollIntoView({block:'start'});
    };
  });
  text('mode',f.complete?'АРХИВ':f.stopped?'АРХИВ  /  ДОСРОЧНАЯ ОСТАНОВКА':'ПРОМЕЖУТОЧНЫЙ СРЕЗ');
  text('stamp',time(f.seconds)+'  /  '+fmt(nfr)+' КАДРОВ');
  text('sub',reciprocal?
    'Реальное время под кадром. Физика тела · '+fmt(f.body_s)+' с. Экспозиции камеры · '+fmt(f.exposure_s)+' с.':
    'Реальное время под кадром. В симуляции прошло '+time(nfr/10)+'.  Два внешних ракурса и вид из глаз.');
  text('day',new Date(f.start).toLocaleString('ru-RU'));
  text('max',' / '+time(f.seconds));
  if(f.site==='terminal'){
    text('mode','ОТДЕЛЬНЫЙ ОПЫТ  /  МЕДИАТЕКА');
    document.querySelector('h1').textContent=f.feed?'Терминал с включённым эфиром':'Первый день у терминала';
  }
  if(f.parent){
    text('mode','ОТДЕЛЬНАЯ ВЕТВЬ');
    document.querySelector('h1').textContent=f.wander?'Продолжение с длинными пробами':'Продолжение опыта';
  }
  text('preview',fmt(ids.length)+' выбранных кадров');
  if(dual)text('handsLegend','Сверху правая рука, снизу левая');
  text('note','Монтаж по времени и событиям. Между эпизодами есть пропуски. Длительности захватов указаны по часам симуляции.');
  [['Путь, м',last[12]],['Касания',last[13]],['Захваты',f.episodes.length],['Удары',last[15]],[updates,last[14]],['Ночи',last[20]]].forEach(([label,num])=>{
    create('b',create('div',el('totals'),label),fmt(num));
  });
  function box(title){
    const b=create('div',el('evidence'));b.className='box';create('h3',b,title);return b;
  }
  function cell(row,value){return create('td',row,String(value));}
  text('metric',reciprocal?'Ошибка / базовая':'Новые виды');
  text('updates',updates);
  text('mechanism',reciprocal?
    'Уставка задаёт скорости базы и положения суставов. Средний выход показывает сигнал приводов за все такты между кадрами. Ошибка прогноза меняет моторные связи MM.':
    'Алгоритм поощрял начало касания и зрительную новизну, снижал подкрепление при ударе.');
  if(reciprocal){
    text('evidenceTitle','Прогноз изменений ощущений');
    create('th',el('quarterHead'),'Физика, с');
    create('th',el('quarterHead'),'Экспозиции, с');
    const {samples,ratio}=f.prediction;
    const b=box('Ошибка относительно базового прогноза · '+precise(ratio));
    create('p',b,'Базовый прогноз предполагает, что ощущения останутся прежними. Число сравнений · '+fmt(samples)+'. '+
      'Сумму квадратов ошибок модели делим на сумму квадратов фактических изменений. Значение ниже 1 означает меньшую ошибку, выше 1 — бо́льшую.');
    if(ratio===null)create('p',b,samples?'Изменение ощущений равно нулю во всех сравнениях. Отношение не определено.':'Нет пар для сравнения.');
    create('p',b,'В каждом кадре показаны нормы изменения, прогноза и их разности. Число коррекций показывает, сколько раз обновились моторные связи. Для проверки навыка нужен отдельный опыт.');
    const match=f.prediction.interference;
    if(match){
      const info=box('Интерференция после измерения');
      create('p',info,'Погашение произошло в '+fmt(match.contacts)+' из '+fmt(samples)+' сравнений. '+
        (match.removed===null?'Энергия изменений равна нулю.':'Доля снятой энергии изменений — '+precise(match.removed*100)+'%.'));
      create('p',info,'Остаток показывает, сколько изменения сохранилось после встречи с прогнозом. Неподтверждённая часть прогноза влияет на обучение. Погашение измеряется уже после прихода ощущений, поэтому его доля не показывает точность прогноза.');
    }
  }
  if(f.terminal && Object.keys(f.terminal).length){
    const t=f.terminal;
    const boxT=box('Показания компьютера');
    create('p',boxT,'Нажатия '+t.presses+' · запросы '+t.requests+' · ответы на экране '+t.received+' · запуски видео '+t.screenings+' · озвучивания '+t.voices+'.');
    if(t.feed_requests)create('p',boxT,'Из общего числа запросов по расписанию эфира отправлено '+t.feed_requests+', получено '+t.feed_received+'.');
    create('p',boxT,'Нажатие кнопки не доказывает, что Baddle понял результат или вообще посмотрел на дисплей.');
  }
  if(ev){
    const b=box('Один кадр, разные команды');
    create('p',b,'В отдельных копиях мира повторены первые четыре шага. Для того же сохранённого состояния на четвёртом кадре считывается моторная команда без случайной пробы. Столбики показывают восемь моторов, число под ними — силу следующего контакта от 0 до 1.');
    const area=create('div',b);area.id='probes';
    ev.snapshots.forEach(([title,s])=>{
      const p=create('button',area,title);p.className='probe';
      p.onclick=()=>{seek(4);el('viewer').scrollIntoView({block:'center'});};
      const bars=create('div',p);bars.className='bars';
      s.motors.forEach((v,i)=>{
        const bar=create('i',bars);
        bar.style.height=(1+Math.abs(v)*15)+'px';bar.style.transform='translateY('+(-v*7.5)+'px)';
        if(v<0)bar.style.background=gold;
        bar.title=ports[i]+' '+v.toFixed(3);
      });
      create('b',p,s.after.toFixed(3));
    });
    create('p',b,ev.matching?'Перед каждой развилкой стереопара, звук и показания тела совпали побайтно. Это проверка одного отклика, без оценки намерения.':'Условия перед развилкой различались. Сравнение требует проверки.');
    if(ev.reload!==null){
      create('p',b,'После сохранения и загрузки итоговой памяти максимальное расхождение моторного ответа на '+ev.cues+' ранних состояниях составило '+ev.reload.toExponential(2)+'.');
    }
    if(ev.probes?.length){
      const boxP=box('Когда касание перестало повторяться');
      create('p',boxP,'Каждая колонка — отдельный замер на том же состоянии перед пятым кадром. Высота показывает силу касания в контрольной копии мира. Замеры расположены по порядку, интервалы времени разные.');
      const samples=create('div',boxP);samples.className='samples';
      const info=create('div',boxP);info.className='sample-info';
      const summary=([n,pressure])=>'Замер на шаге '+fmt(n)+'   ·   '+time(r[n-1][0])+' от старта   ·   контакт '+pressure.toFixed(3);
      ev.probes.forEach(sample=>{
        const [n,pressure]=sample;
        if(n>nfr)return;
        const button=create('button',samples);
        button.style.setProperty('--pressure',pressure*100+'%');
        button.style.setProperty('--color',pressure?mint:gold);
        button.title=summary(sample);
        button.setAttribute('aria-label',button.title);
        button.onfocus=button.onmouseenter=()=>info.textContent=button.title;
        button.onclick=()=>{seek(n);el('viewer').scrollIntoView({block:'start'});};
      });
      const hit=ev.probes.filter(s=>s[1]>0);
      const miss=hit.length&&ev.probes.find(s=>s[0]>hit[hit.length-1][0]);
      info.textContent=summary(ev.probes[0]);
      if(miss)create('p',boxP,'Последний положительный замер на шаге '+fmt(hit[hit.length-1][0])+'. Следующая проверка на шаге '+fmt(miss[0])+' контакта уже не дала. Нажатие на колонку показывает момент основного опыта, когда считывалась команда.');
    }
    if(ev.trials.length){
      const o=box('Перенос в другие условия');
      create('p',o,'Слева исходная память, справа итоговая. В каждом испытании '+ev.horizon+' действий с одинаковым начальным ощущением и одинаковыми случайными добавками на каждом шаге. Обучение моторных связей во время проверки выключено.');
      const wrap=create('div',o);wrap.className='scroll';
      const table=create('table',wrap),head=create('tr',table);
      ['Сцена','Контакт, кадры','Захваты','Удар, кадры','Путь, м'].forEach(v=>create('th',head,v));
      ev.trials.forEach(row=>{
        const tr=create('tr',table);cell(tr,labels[row[0]]+' · '+row[1]);
        for(let i=2;i<10;i+=2)cell(tr,fmt(row[i])+' → '+fmt(row[i+1]));
      });
    create('p',o,'Частые касания могут означать и удержание, и упор в стену. Восемь коротких проб позволяют увидеть разницу поведения, но не доказывают освоение задачи.');
    }else if(ev.matched===false)create('p',b,'Условия парных проб различались. Результаты переноса не сопоставлялись.');
  }else if(!reciprocal)create('p',el('evidence'),'Для оценки переноса навыков нужен отдельный контрольный прогон.');
  for(const q of f.quarters){
    const row=create('tr',el('quarters'));
    const metric=reciprocal?precise(q.prediction.ratio):q.novel;
    [time(r[q.start-1][0]),fmt(q.travel),q.touch,q.hits,metric,q.updates].forEach(v=>cell(row,v));
    if(reciprocal){
      cell(row,fmt(q.body_s));cell(row,fmt(q.exposure_s));
      row.title='Число сравнений · '+fmt(q.prediction.samples);
    }
    row.onclick=()=>{seek(q.start);el('viewer').scrollIntoView({block:'start'});};
  }
  const zones=Object.entries(f.zones).map(([k,v])=>(labels[k]||k)+' · '+
    (reciprocal?'≈ '+fmt(f.zone_seconds[k])+' с':time(v/10))).join('    /    ');
  text('method','Зафиксировано '+fmt(f.paired)+' стереопар. Здесь отмечены все зоны, в которых побывало тело. '+zones+'. Максимальное удаление от старта '+fmt(f.furthest)+' м.'+(f.parent?' Показаны изменения после загрузки исходной точки.':''));
  text('fileInfo','В автономной копии есть ключевые моменты и весь журнал движения. Чтобы просмотреть каждый кадр, выберите локальный views.bin ('+fmt(f.total_size/1048576)+' МиБ) из папки эксперимента. Файл остаётся на этом компьютере.');
  text('hash','SHA-256 исходного манифеста  '+f.source+(ev?.bundle?'    /    SHA-256 итоговой памяти  '+ev.bundle:''));
  el('load').onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    const bytes=new Uint8Array(await file.slice(0,2).arrayBuffer());
    if(file.size!==f.total_size||bytes[0]!==255||bytes[1]!==216){
      text('fileMsg','Размер или формат файла не совпадает с записью.');return;
    }
    raw=file;seek(frame);text('preview','Все кадры');
    text('note',reciprocal?'Полная локальная запись. Между кадрами может пройти разное число тактов физики.':
      'Полная локальная запись. При 10 кадрах в секунду показ идёт по часам симуляции.');
    text('fileMsg','Подключена полная запись. Ползунок теперь выбирает каждый кадр.');
  };
  strip();camera(0);
})();
