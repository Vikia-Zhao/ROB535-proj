/* Interactive teaching examples. All numbers are illustrative, not run evidence. */
(() => {
  'use strict';
  const navy = '#00274c', blue = '#1679ad', green = '#237b63', red = '#b94636', gray = '#667681';
  const errors = [.06,.08,.11,.13,.16,.18,.20,.24,.26,.29,.33,.38,.42,.47,.52,.58,.60,.71,.80];
  const text = (x,y,s,size=25,color=navy,weight=400,anchor='start') => `<text x='${x}' y='${y}' font-size='${size}' fill='${color}' font-weight='${weight}' text-anchor='${anchor}'>${s}</text>`;
  const line = (x1,y1,x2,y2,color=gray,width=2,extra='') => `<line x1='${x1}' y1='${y1}' x2='${x2}' y2='${y2}' stroke='${color}' stroke-width='${width}' ${extra}/>`;
  const rect = (x,y,w,h,fill,stroke='none') => `<rect x='${x}' y='${y}' width='${w}' height='${h}' rx='3' fill='${fill}' stroke='${stroke}'/>`;
  const dot = (x,y,color,r=7) => `<circle cx='${x}' cy='${y}' r='${r}' fill='${color}'/>`;
  const svg = (content,height=470,label='') => `<svg viewBox='0 0 1450 ${height}' role='img' aria-label='${label}' xmlns='http://www.w3.org/2000/svg'>${content}</svg>`;
  const path = (points,color,width=4,extra='') => `<path d='${points.map((p,i)=>(i?'L':'M')+p.join(',')).join(' ')}' fill='none' stroke='${color}' stroke-width='${width}' ${extra}/>`;

  // Exact double-integrator trajectories for the teaching example.
  function stateAt(t,switchTime) {
    const nominal = Math.min(t,switchTime);
    const braking = Math.max(0,Math.min(2,t-switchTime));
    return {p:6*nominal+6*braking-1.5*braking*braking,v:6-3*braking};
  }
  function gatekeeper(step) {
    const px = p=>75+p*75, py = v=>410-v*31;
    let s = text(75,30,'Candidate preview on the road',25,navy,700);
    s += rect(55,65,960,64,'#edf2f5')+rect(px(10),65,190,64,'#f5dbd5');
    s += text(px(10)+15,54,'Obstacle',24,red,700);
    s += text(75,151,'Rejected candidates are simulated here. The car never executes them.',18,gray);
    s += text(75,184,'State trajectory: position and speed',25,navy,700);
    s += rect(75,196,750,214,'#f6faf8')+rect(px(10),196,190,214,'#f5dbd5');
    s += text(120,345,'Safe set B',22,green,700);
    s += line(75,410,1015,410)+line(75,195,75,410);
    s += `<text x='12' y='330' transform='rotate(-90 12 330)' font-size='20' fill='${gray}'>Speed (m/s)</text>`;
    s += text(1020,472,'Position (m)',20,gray,400,'end');
    for (const v of [0,3,6]) s += text(60,py(v)+6,String(v),20,navy,400,'end');
    for (const p of [0,3,6,9,12]) s += text(px(p),438,String(p),20,navy,400,'middle');
    s += line(75,410,px(9.8),410,green,9)+text(235,462,'Backup set C: stopped states before the obstacle',22,green,700);
    if (step>=1) {
      s += line(75,py(6),px(12),py(6),blue,4,"stroke-dasharray='9 6'");
      s += line(75,98,px(12),98,blue,3,"stroke-dasharray='9 6'");
      s += text(555,py(6)-17,'Nominal trajectory',22,blue,700);
    }
    if (step>=2) {
      for (const ts of [.9,.6,.3]) {
        const selected = step>=4 && ts===.6;
        const rejected = step>=3 && ts===.9;
        const color = selected ? green : rejected ? red : '#8b9eaa';
        const points = Array.from({length:61},(_,i)=>{const st=stateAt(ts+2*i/60,ts);return [px(st.p),py(st.v)];});
        s += path(points,color,selected?6:3,selected||rejected?'':"stroke-dasharray='5 5'");
        s += dot(px(6*ts),py(6),color,6)+dot(px(6*ts+6),py(0),color,6);
        s += text(px(6*ts),py(6)-17,`Tₛ=${ts.toFixed(1)} s`,20,color,700,'middle');
      }
    }
    if (step>=4) s += line(75,py(6),px(3.6),py(6),blue,6);
    s += `<g data-car transform='translate(${px(0)},98)'>${rect(-20,-13,40,26,navy)}${rect(-5,-10,17,20,'#cadde9')}</g>`;
    s += `<circle data-state cx='75' cy='${py(6)}' r='10' fill='${navy}' stroke='white' stroke-width='2'/>`;
    const panels = [
      ['Start from the current state','The car moves toward an obstacle.','Position and speed define its state.','The green line is the backup set:','zero speed, before the obstacle.'],
      ['Propose nominal motion','The nominal controller keeps','the desired speed.','This unchecked trajectory','would reach the obstacle.'],
      ['Construct several candidates','Follow the nominal trajectory','until a switching time Tₛ.','Then apply the same braking','controller to each candidate.'],
      ['Reject the latest switch','Tₛ = 0.9 s: braking begins late.','The trajectory enters the obstacle','before the car stops.','A backup controller alone','does not make a candidate safe.'],
      ['Accept an earlier switch','Tₛ = 0.6 s: the entire motion','avoids the obstacle and reaches C.','It is the longest passing option','in this tested set.','The 0.3 s option is not needed.'],
      ['Commit the accepted trajectory','Store nominal motion plus backup.','The car can follow this plan','all the way to a safe stop.','Backup control keeps it in C.']
    ];
    const panel = panels[step];
    s += text(1060,85,panel[0],25,navy,700);
    panel.slice(1).forEach((t,i)=>s+=text(1060,139+i*43,t,22));
    return svg(s,490,'Gatekeeper candidates in position-speed space with an obstacle and an invariant stopped backup set');
  }

  function conformal(step) {
    let s = text(45,45,step<3?'CALIBRATION: past scenes with known outcomes':'PREDICTION: a new scene',25,navy,700);
    if (step<2) {
      s += text(55,108,'Past scene',23,gray)+text(345,108,'Model prediction',23,blue)+text(720,108,'Observed later',23,red);
      if (step===1) s += text(1120,108,'Absolute error',23,green);
      const rows=[['A',10,10.6],['B',7,6.8],['C',14,14.8]];
      rows.forEach(([name,pred,truth],i)=>{
        const y=168+i*88;
        s+=text(88,y,name,30,navy,700)+text(385,y,`${pred.toFixed(1)} m`,31,blue,700)+text(770,y,`${truth.toFixed(1)} m`,31,red,700);
        s+=line(200,y-10,305,y-10)+line(560,y-10,680,y-10);
        if(step===1) s+=text(1155,y,`${Math.abs(truth-pred).toFixed(1)} m`,31,green,700);
      });
      s+=text(55,435,step===0?'Use the same fixed predictor for every example.':'Error = |observed position − predicted position|. Scene A gives |10.6 − 10.0| = 0.6 m.',27,navy,700);
      s+=text(55,480,'Illustrative examples. Three of the nineteen calibration pairs are shown.',20,gray);
    } else if (step===2) {
      s+=text(55,108,'Repeat for all 19 examples, then sort their errors.',28);
      errors.forEach((e,i)=>{
        const x=64+i*67,h=e*270;
        s+=rect(x,365-h,38,h,i===18?green:blue)+text(x+19,396,String(i+1),18,gray,400,'middle');
      });
      s+=text(55,445,'At 95% target coverage, choose the 19th error: q = 0.8 m.',31,green,700);
      s+=text(55,484,'q is the saved error threshold. The next slide explains the rank calculation.',22,gray);
    } else {
      s+=text(55,109,'New scene',28,navy,700)+text(395,109,'Fixed predictor',28,blue,700)+text(825,109,'Predicted position: 12 m',30,blue,700);
      s+=line(225,99,350,99)+line(635,99,775,99);
      s+=text(55,188,'Use the saved q = 0.8 m. The true future position is still unknown.',29);
      s+=rect(310,250,740,90,'#e3f0eb',green)+line(110,295,1300,295,gray,2)+dot(680,295,blue,11);
      for (const [x,label] of [[310,'11.2 m'],[680,'12 m'],[1050,'12.8 m']]) s+=line(x,285,x,305,navy,2)+text(x,378,label,26,navy,700,'middle');
      s+=text(55,455,'Output: [prediction − q, prediction + q] = [11.2, 12.8] m.',31,green,700);
    }
    return svg(s,510,'Conformal calibration from past prediction errors followed by a prediction interval for an unseen outcome');
  }

  function quantile(step) {
    const target=step===0?.95:.90, rank=Math.ceil(20*target), q=errors[rank-1];
    let s=text(60,35,'Sorted absolute errors (m)',24,navy,700);
    for(const val of [0,.4,.8]) s+=line(75,280-val*250,1390,280-val*250,'#d6e0e5',1)+text(55,286-val*250,val.toFixed(1),19,gray,400,'end');
    errors.forEach((e,i)=>{
      const x=88+i*67,selected=i===rank-1;
      s+=rect(x,280-e*250,38,e*250,selected?green:blue)+text(x+19,309,String(i+1),19,gray,400,'middle');
      if(selected) s+=text(x+19,280-e*250-18,`q=${q.toFixed(2)}`,23,green,700,'middle');
    });
    s+=text(60,365,`${Math.round(target*100)}% target: round 20 × ${target.toFixed(2)} up to rank ${rank}. Select q = ${q.toFixed(2)} m.`,30,green,700);
    s+=text(60,410,'The extra 1 in N + 1 accounts for the new example alongside the 19 calibration examples.',24);
    return svg(s,435,'Sorted calibration errors showing the finite-sample conformal threshold');
  }

  function init() {
    const demos=[];
    document.querySelectorAll('.teaching-demo').forEach(root=>{
      const kind=root.dataset.demo;
      const count=kind==='gatekeeper'?6:kind==='conformal'?4:2;
      let step=0, timer=null, frame=null;
      root.innerHTML=`<div class='demo-screen'></div><div class='demo-controls'><button type='button' data-back>Previous step</button><button type='button' data-next>Next step</button><button type='button' data-play>Play</button><span class='demo-status' aria-live='polite'></span></div>`;
      const screen=root.querySelector('.demo-screen'), back=root.querySelector('[data-back]'), next=root.querySelector('[data-next]'), play=root.querySelector('[data-play]'), status=root.querySelector('.demo-status');
      function stop() { clearInterval(timer);timer=null;cancelAnimationFrame(frame);frame=null;play.textContent='Play'; }
      function draw() {
        cancelAnimationFrame(frame);
        screen.innerHTML=kind==='gatekeeper'?gatekeeper(step):kind==='conformal'?conformal(step):quantile(step);
        back.disabled=step===0; next.disabled=step===count-1;
        status.textContent=kind==='quantile'?`Target coverage: ${step===0?'95':'90'}%`:`Step ${step+1} of ${count}`;
        if(kind==='quantile') {back.textContent='95% coverage';next.textContent='90% coverage';play.hidden=true;}
        if(kind==='gatekeeper' && step>=3) {
          const ts=step===3?.9:.6, duration=ts+2;
          const car=screen.querySelector('[data-car]'), state=screen.querySelector('[data-state]');
          const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
          let start;
          const move=now=>{
            if(start===undefined) start=now;
            const f=reduced?1:Math.min(1,(now-start)/3200);
            const st=stateAt(duration*f,ts);
            car.setAttribute('transform',`translate(${75+75*st.p},98)`);
            state.setAttribute('cx',String(75+75*st.p));state.setAttribute('cy',String(410-31*st.v));
            if(f<1) frame=requestAnimationFrame(move);
          };
          frame=requestAnimationFrame(move);
        }
      }
      back.addEventListener('click',()=>{stop();step=Math.max(0,step-1);draw();});
      next.addEventListener('click',()=>{stop();step=Math.min(count-1,step+1);draw();});
      play.addEventListener('click',()=>{
        if(timer) {stop();return;}
        step=0;draw();play.textContent='Pause';
        timer=setInterval(()=>{if(step===count-1){stop();return;}step++;draw();},5200);
      });
      draw(); demos.push({root,stop});
    });
    const pauseHidden=()=>demos.forEach(d=>{if(!d.root.closest('section').classList.contains('present'))d.stop();});
    if(typeof Reveal!=='undefined') Reveal.on('slidechanged',pauseHidden);
    document.addEventListener('visibilitychange',()=>{if(document.hidden)demos.forEach(d=>d.stop());});
  }
  if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',init); else init();
})();
