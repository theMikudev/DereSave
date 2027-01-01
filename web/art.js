/* DereSave's eye. The marks are generated locally from a fixed alphabet.
   Nothing typed into the editor is ever used to draw the illustration. */
(() => {
  'use strict';
  const canvas = document.querySelector('#form');
  const g = canvas.getContext('2d');
  if (!g) return;
  const art = canvas.parentElement;
  const motion = document.querySelector('#motion');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const {sin, cos, exp, pow, PI, abs} = Math;
  const tau = 2 * PI, W = 720, H = 480;
  let seed;
  function random() {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const sample = (a,b) => a + random() * (b-a);
  function polar(c, a, r, move=false) {
    c[move ? 'moveTo' : 'lineTo'](cos(a)*r, sin(a)*r);
  }
  function dot(c, x,y,r,color) {
    c.fillStyle=color;
    c.beginPath(); c.arc(x,y,r,0,tau); c.fill();
  }
  function circle(c, r, color, width=1) {
    c.beginPath(); c.arc(0,0,r,0,tau);
    c.strokeStyle=color; c.lineWidth=width; c.stroke();
  }
  let ink, muted, blue, paper, night, ratio;
  let lid, shell, iris, details;
  function layer(width, height, paint) {
    const off = document.createElement('canvas');
    off.width = Math.ceil(width * ratio);
    off.height = Math.ceil(height * ratio);
    const c = off.getContext('2d');
    c.scale(off.width / width, off.height / height);
    c.translate(width/2, height/2);
    paint(c);
    return (x=0, y=0) => g.drawImage(off,x-width/2,y-height/2,width,height);
  }
  const rx = 260;
  function arc(u,s) {
    const b = Math.max(0,1-u*u);
    return s*(s<0?111:100)*pow(b,1.3)*(1+u*.026*s);
  }
  function eyelid(c) {
    c.beginPath();
    for(let i=0;i<=200;i++) {
      const u=i/100-1;
      c[i?'lineTo':'moveTo'](u*rx,arc(u,-1));
    }
    for(let i=200;i>=0;i--){
      const u=i/100-1;
      c.lineTo(u*rx,arc(u,1));
    }
    c.closePath();
  }
  function drawLid(c) {
    eyelid(c); c.fillStyle=paper; c.fill();
    c.save(); c.clip();
    // Fine orbit rings and radial ticks reference the precision of the offset ruler.
    for(let j=0;j<21;j++) {
      c.globalAlpha=.54*exp(-j*.17);
      circle(c,114+j*4.8,muted, j%5===0?1.1:.55);
    }
    for(let j=0;j<240;j++){
      const a=j/240*tau;
      c.beginPath();
      polar(c,a,j%5===0?113:116,true); polar(c,a,119);
      c.lineWidth=.85; c.globalAlpha=.53; c.strokeStyle=muted; c.stroke();
    }
    c.restore();
  }
  function drawShell(c) {
    const chars='0110;/>}]{[]#=*·+⋅:|%:@!+-×{}=~░::∙·';
    c.textAlign='center'; c.textBaseline='middle';
    // Successive lines follow the same contour but depart at the corners.
    for(const s of [-1,1]){
      for(let j=0;j<16;j++) {
        const length=rx+4*j;
        const period=8.15+sin(j*3.1)*.7;
        for(let x=-length+sample(0,period);x<length;x+=period) {
          const u=x/length;
          const weight=1-u*u;
          const fade=pow(Math.max(.02,weight),.33);
          const deviation=j*.47;
          const angle= Math.atan((arc(u+.001,s)-arc(u-.001,s))/(length*.002));
          const edge = arc(u,s);
          const y=edge+s*(5.2+j*9.3)*(1-.45*u*u)+sample(-deviation,deviation);
          const opacity=exp(-j*.21)*fade*(s>0?.95:1.04);
          if(random()<Math.max(0,(j-3)*.035))continue;
          c.globalAlpha=Math.min(1,opacity*sample(.63,1.35));
          c.fillStyle= random()<.7?ink:blue;
          if(random()<.66 || j<3) {
            const glyph = chars[Math.floor(random()*chars.length)];
            c.save();
            c.translate(x+sample(-deviation,deviation),y);
            c.rotate(angle*(1-j/26));
            c.font=(random()>.57?'600 ':'')+(j<3?11:10)+'px Consolas, monospace';
            c.fillText(glyph,0,0); c.restore();
          } else {
            const a = sample(.8,2.1);
            c.fillRect(x-a/2,y-a/2,a,a);
          }
        }
      }
      // A dense engraved ribbon around the lid keeps the silhouette legible at small sizes.
      for(let j=0;j<9;j++){
        c.beginPath();
        for(let i=0;i<=270;i++) {
          const u=i/135-1;
          const x=(rx+j*3)*u;
          const y=arc(u,s)+s*(j*1.7-1)*(1-.5*u*u);
          c[i?'lineTo':'moveTo'](x,y);
        }
        c.strokeStyle=j%3?ink:blue;
        c.globalAlpha=j===0?.81:Math.max(.05,.4-j*.042);
        c.lineWidth=j===0?1.5:.65; c.stroke();
      }
    }
    // A restrained scattering at the ends. Scatter is seeded, so resizes do not shimmer.
    for(let i=0;i<3900;i++) {
      const x=sample(-341,341), y=sample(-190,190);
      const u=x/rx;
      const edge=abs(y)-abs(arc(u,Math.sign(y)||1));
      if(edge<0)continue;
      c.globalAlpha=sample(.08,.72)*exp(-edge*.013)*Math.min(1,(343-abs(x))/70);
      const side=sample(.5,2);
      c.fillStyle=random()>.6?blue:ink; c.fillRect(x,y,side,side);
    }
  }
  function drawIris(c) {
    const pal=night?['#172031','#5977a9','#adc5e7','#426aae','#182336']:
      ['#07152b','#144582','#507bb6','#163e74','#071833'];
    const grad=c.createRadialGradient(0,0,42,0,0,107);
    [.0,.18,.55,.88,1].forEach((t,i)=>grad.addColorStop(t,pal[i]));
    dot(c,0,0,107,grad);
    // Filaments fan out in slightly different directions, like engraved glass.
    for(let i=0;i<2300;i++) {
      const a=tau*i/2300;
      const phase=sin(a*39+cos(a*13))*2.4;
      const start=sample(40,84);
      const end=sample(86,106);
      c.beginPath(); polar(c,a,start,true);
      for(let r=start+2;r<=end;r+=2) {
        const k=(r-start)/(end-start);
        polar(c,a+.012*sin(r*.13+phase)+sample(-.008,.008)*k,r);
      }
      c.lineWidth=sample(.34,1.05);
      c.globalAlpha=sample(.08,.68);
      c.strokeStyle=random()>.49?'#daeaff':'#021739'; c.stroke();
    }
    for(let i=0;i<1700;i++){
      const a=sample(0,tau),r=sample(49,106);
      c.globalAlpha=sample(.04,.65);
      dot(c,cos(a)*r,sin(a)*r,sample(.2,.82),i%2?'#e1efff':'#021b40');
    }
    c.globalAlpha=.72; circle(c,105,ink,1.4); circle(c,107,blue,.58);
    c.globalAlpha=.9; circle(c,96,'#cedff9',.48);
    c.globalAlpha=.67; circle(c,92,'#c6daff',.46);
    for(let j=0;j<168;j++){
      const a=tau*j/168;
      c.beginPath(); polar(c,a,j%7===0?95:97,true); polar(c,a,101);
      c.lineWidth=.77; c.strokeStyle='#cbdfff'; c.globalAlpha=j%7===0?.84:.43; c.stroke();
    }
    c.globalAlpha=.82; circle(c,48,'#ecf5ff',.7);
    c.globalAlpha=.56; circle(c,52,'#d7e8ff',.55);
    c.globalAlpha=1;
    const pupil=c.createRadialGradient(-13,-15,2,0,0,48);
    pupil.addColorStop(0,'#142d53');pupil.addColorStop(.66,'#060f21');pupil.addColorStop(1,'#010817');
    dot(c,0,0,45,pupil);
    const glare=c.createLinearGradient(-68,-69,28,-1);
    glare.addColorStop(0,'rgba(235,246,255,.55)');
    glare.addColorStop(1,'rgba(192,225,255,0)');
    c.fillStyle=glare;
    c.beginPath(); c.arc(0,0,86,3.54,5.72); c.quadraticCurveTo(-40,-83,-80,-34); c.fill();
    dot(c,-23,-25,7,'rgba(252,254,255,.94)');
    dot(c,-8,-30,2.45,'rgba(230,242,255,.93)');
    circle(c,44,'#16345d',1);
  }
  function drawScales(c) {
    c.lineWidth=.8;
    for(const sign of [-1,1]){
      for(let i=0;i<57;i++) {
        const x=(i-28)*11.5;
        let y=sign*197;
        const len=i%7===0?8:3;
        c.strokeStyle=muted;
        c.globalAlpha=(i%7===0?.72:.32)*(.95-abs(i-28)/50);
        c.beginPath(); c.moveTo(x,y); c.lineTo(x,y+len*sign); c.stroke();
      }
      c.globalAlpha=.62;
      c.strokeStyle=blue;
      c.beginPath();c.moveTo(sign*322-6,0);c.lineTo(sign*322+6,0);
      c.moveTo(sign*322,-6);c.lineTo(sign*322,6);c.stroke();
    }
  }
  let x=0,y=0,targetX=0,targetY=0,time=0,last=0,flash=-20;
  let frame=0,visible=true,paused=false;
  let fullPaint=true;
  function draw() {
    const w=canvas.width,h=canvas.height;
    const scale=Math.min(w/W,h/H);
    const progress=(time-flash)/1.3;
    const sweeping=progress>=0&&progress<1;
    g.save();
    g.setTransform(scale,0,0,scale,w/2,h/2);
    if(!fullPaint&&!sweeping){
      // Only the iris moves between scans. Preserve the static outer glyphs.
      g.beginPath();g.rect(-162,-155,324,310);g.clip();
    }
    g.clearRect(-W/2,-H/2,W,H);
    if(fullPaint||sweeping)details();
    fullPaint=sweeping;
    g.save();
    g.rotate(-.083);
    const dx=x+(reduced.matches?0:6*sin(time*.78)*cos(time*.31));
    const dy=y+(reduced.matches?0:3*cos(time*.46));
    const pulse=Math.max(0,sin(Math.min(progress,1)*PI));
    lid();
    g.save();
    eyelid(g);g.clip();
    g.translate(dx,dy-5);
    g.rotate(.015*dx);
    iris();
    g.restore();
    shell();
    g.restore();
    if(sweeping){
      const offset=progress*624-312;
      const beam=g.createLinearGradient(offset-65,0,offset,0);
      beam.addColorStop(0,'rgba(121,179,255,0)');beam.addColorStop(1,'rgba(127,173,235,.4)');
      g.globalAlpha=pulse;
      g.fillStyle=beam;g.fillRect(offset-65,-194,65,388);
      g.fillStyle=blue;g.fillRect(offset,-194,1.25,388);
      g.globalAlpha=1;
    }
    g.restore();
  }
  function running() {return !paused&&!reduced.matches&&visible&&!document.hidden}
  function animate(now){
    if (!running()) return;
    if(now-last>=(abs(x-targetX)+abs(y-targetY)>.09?14:32)){
      const dt=Math.min(.09,(now-last)/1000);
      time+=dt;last=now;
      const a=1-exp(-dt*7);
      x+=(targetX-x)*a; y+=(targetY-y)*a;
      draw();
    }
    frame=requestAnimationFrame(animate);
  }
  function resume(){
    cancelAnimationFrame(frame);
    motion.hidden=reduced.matches;
    motion.setAttribute('aria-label',paused?tr('Play animation','Animation abspielen'):tr('Pause animation','Animation anhalten'));
    motion.querySelector('path').setAttribute('d',paused?'M7 5l11 7-11 7z':'M9 6v12M15 6v12');
    if(running())frame=requestAnimationFrame(animate);
  }
  function resize(force=false){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const dpr=Math.min(2.5,Math.max(1.5,devicePixelRatio));
    const changed=canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr);
    if(changed){
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
      fullPaint=true;
    }
    const scale=Math.max(1.5,Math.ceil(Math.min(canvas.width/W,canvas.height/H)*2)/2);
    const isDark=document.documentElement.dataset.scheme==='dark';
    if(force||scale!==ratio||isDark!==night){
      fullPaint=true;
      ratio=scale;
      const style=getComputedStyle(document.documentElement);
      const token=name=>style.getPropertyValue('--eye-'+name).trim();
      ink=token('ink'); muted=token('muted'); blue=token('blue'); paper=token('paper');
      night=style.getPropertyValue('--night').trim()==='1';
      seed=81348;
      shell=layer(W,H,drawShell);
      iris=layer(224,224,drawIris);
      lid=layer(544,256,drawLid);
      details=layer(W,H,drawScales);
    }
    if(fullPaint)draw();
    art.classList.add('painted');resume();
  }
  motion.addEventListener('click',()=>{paused=!paused;resume()});
  art.addEventListener('pointermove',e=>{
    if(!running()||e.pointerType!=='mouse')return;
    const r=art.getBoundingClientRect();
    targetX=((e.clientX-r.left)/r.width-.5)*68;
    targetY=((e.clientY-r.top)/r.height-.5)*40;
  });
  art.addEventListener('pointerleave',()=>{targetX=targetY=0});
  reduced.addEventListener('change',()=>{
    x=y=targetX=targetY=0;flash=-20;
    if(iris)draw();resume();
  });
  document.addEventListener('visibilitychange',resume);
  window.addEventListener('ngtheme',()=>resize(true));
  window.addEventListener('nglocale',resume);
  window.addEventListener('ngscan',()=>{if(running())flash=time});
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;if(visible)resize();else resume()}).observe(canvas);
  new ResizeObserver(()=>resize()).observe(canvas);
  resize(true);
})();
