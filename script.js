(() => {
'use strict';

// ---------- settings (exact) ----------
const SIM_RES        = 224;    // sim height in texels
const INK_RES        = 448;    // ink height in texels
const PRESSURE_ITERS = 14;     // pressure cleared each frame
const SPRING_K       = 30;     // critically damped, 1/s
const BRUSH_RADIUS   = 0.022;  // fraction of screen height
const VEL_SCALE      = 6400;   // (move px / screen px) * 6400 -> sim texels/frame
const INK_ADD        = 1.0;    // per frame
const INK_CAP        = 4.0;
const INK_FADE       = 0.986;  // per frame
const VEL_FADE       = 0.966;  // per frame
const INK_BLUR_PX    = 10;     // at INK_RES, applied twice
const REVEAL_AT      = 0.1;
const BAND_PX        = 130;    // liquid-glass band width (CSS px, inward)

const canvas = document.getElementById('c');
const video  = document.getElementById('v');
const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, premultipliedAlpha: false });
if (!gl) { document.body.innerHTML = '<p style="color:#888;font:14px sans-serif;padding:2em">WebGL2 is required.</p>'; return; }
gl.getExtension('EXT_color_buffer_float');
gl.getExtension('OES_texture_float_linear');

// ---------- shaders ----------
const VERT = `#version 300 es
in vec2 aPos; out vec2 vUv;
void main(){ vUv = aPos*0.5+0.5; gl_Position = vec4(aPos,0.,1.); }`;

const HEAD = `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 vUv; out vec4 o;
`;

const FS = {
  // capsule splat, distance measured in height-normalised units
  splat: HEAD + `
uniform sampler2D uSrc; uniform float uAspect, uRadius;
uniform vec2 uA, uB; uniform vec3 uValue; uniform float uCap; uniform int uMode;
float capsule(vec2 p, vec2 a, vec2 b){
  vec2 pa=p-a, ba=b-a; float h=clamp(dot(pa,ba)/max(dot(ba,ba),1e-9),0.,1.);
  return length(pa-ba*h);
}
void main(){
  vec2 p = vec2(vUv.x*uAspect, vUv.y);
  float d = capsule(p, uA, uB);
  float m = 1.0 - smoothstep(uRadius*0.55, uRadius, d);
  vec4 c = texture(uSrc, vUv);
  if (uMode==0) { c.xy += uValue.xy * m; }                 // velocity
  else          { c.x = min(c.x + uValue.x*m, max(c.x,uCap)); } // ink
  o = c;
}`,
  divergence: HEAD + `
uniform sampler2D uVel; uniform vec2 uTexel;
void main(){
  float L=texture(uVel,vUv-vec2(uTexel.x,0)).x, R=texture(uVel,vUv+vec2(uTexel.x,0)).x;
  float B=texture(uVel,vUv-vec2(0,uTexel.y)).y, T=texture(uVel,vUv+vec2(0,uTexel.y)).y;
  o = vec4(0.5*(R-L+T-B),0,0,1);
}`,
  jacobi: HEAD + `
uniform sampler2D uP, uDiv; uniform vec2 uTexel;
void main(){
  float L=texture(uP,vUv-vec2(uTexel.x,0)).x, R=texture(uP,vUv+vec2(uTexel.x,0)).x;
  float B=texture(uP,vUv-vec2(0,uTexel.y)).x, T=texture(uP,vUv+vec2(0,uTexel.y)).x;
  o = vec4((L+R+B+T-texture(uDiv,vUv).x)*0.25,0,0,1);
}`,
  gradient: HEAD + `
uniform sampler2D uP, uVel; uniform vec2 uTexel;
void main(){
  float L=texture(uP,vUv-vec2(uTexel.x,0)).x, R=texture(uP,vUv+vec2(uTexel.x,0)).x;
  float B=texture(uP,vUv-vec2(0,uTexel.y)).x, T=texture(uP,vUv+vec2(0,uTexel.y)).x;
  vec2 v = texture(uVel,vUv).xy - 0.5*vec2(R-L,T-B);
  o = vec4(v,0,1);
}`,
  // uv - dt * vel * simTexel ; vel in sim texels / frame
  advect: HEAD + `
uniform sampler2D uVel, uSrc; uniform vec2 uSimTexel; uniform float uDt, uFade;
void main(){
  vec2 uv = vUv - uDt * texture(uVel,vUv).xy * uSimTexel;
  o = texture(uSrc, uv) * uFade;
}`,
  // separable gaussian, 2N+1 taps spread over +-radius texels
  blur: HEAD + `
uniform sampler2D uSrc; uniform vec2 uDir; uniform float uRadius;
void main(){
  int N = int(clamp(ceil(uRadius), 1.0, 48.0));   // <= 1 texel per tap
  float sigma = uRadius*0.5; float step = uRadius/float(N);
  vec4 acc=vec4(0); float w=0.;
  for(int i=-48;i<=48;i++){
    if (i < -N || i > N) continue;
    float x=float(i)*step; float k=exp(-0.5*x*x/(sigma*sigma));
    acc += texture(uSrc, vUv + uDir*x)*k; w+=k;
  }
  o = acc/w;
}`,
  // binarised reveal mask (for building the band field)
  mask: HEAD + `
uniform sampler2D uInk; uniform float uAt;
void main(){ float i=texture(uInk,vUv).x; o=vec4(smoothstep(uAt*0.6,uAt*1.4,i),0,0,1); }`,
  composite: HEAD + `
uniform sampler2D uInk, uShape, uVideo;
uniform vec2 uCss;          // css px size
uniform vec2 uShapeTexel;
uniform vec2 uCover;        // video uv scale for object-fit: cover
uniform float uAt, uHasVideo;
vec2 vid(vec2 uv){ return (uv-0.5)*uCover+0.5; }
vec3 V(vec2 uv, float lod){ return textureLod(uVideo, vid(uv), lod).rgb; }
void main(){
  vec2 uv = vUv;
  float ink = texture(uInk, uv).x;
  float reveal = smoothstep(uAt*0.75, uAt*1.25, ink);

  // band field: 0.5 at the stroke edge -> ~1 at BAND_PX inside
  float s  = texture(uShape, uv).x;
  float sL = texture(uShape, uv-vec2(uShapeTexel.x,0)).x, sR = texture(uShape, uv+vec2(uShapeTexel.x,0)).x;
  float sB = texture(uShape, uv-vec2(0,uShapeTexel.y)).x, sT = texture(uShape, uv+vec2(0,uShapeTexel.y)).x;
  vec2 g = vec2(sR-sL, sT-sB);
  float gLen = length(g);
  vec2 n = gLen > 1e-6 ? g/gLen : vec2(0);        // points inward
  float slope = smoothstep(0.0, 0.03, gLen);       // fades refraction where the field is flat

  float t = smoothstep(0.5, 0.985, s);            // 0 at edge, 1 at band depth
  float prof = (1.0-t); prof *= prof;             // lens profile, strongest at the rim

  // lens: content near the rim is pulled from further inside (refracts toward the edge)
  vec2 px2uv = 1.0/uCss;
  float bend = 46.0 * prof * slope;
  vec2 off = n * bend * px2uv;
  float lod = prof * 1.8;                          // soft blur in the band
  vec3 col;
  col.r = V(uv + off*1.06, lod).r;
  col.g = V(uv + off*1.00, lod).g;
  col.b = V(uv + off*0.93, lod).b;

  // gentle glass body: slight lift toward the rim, soft directional sheen
  float sheen = max(dot(n, normalize(vec2(-0.6, 0.8))), 0.0);
  col *= 1.0 + 0.10*prof;
  col += vec3(1.0,0.96,0.9) * 0.05 * prof * slope * sheen;

  // faint glow outside the stroke
  float outside = clamp(s*2.0, 0.0, 1.0);
  vec3 glow = V(uv, 5.0) * 0.22 * outside*outside;

  vec3 c = mix(glow, col, reveal) * uHasVideo;
  o = vec4(c, 1);
}`,
};

function compile(type, src){
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + '\n' + src);
  return s;
}
const vs = compile(gl.VERTEX_SHADER, VERT);
function program(fs){
  const p = gl.createProgram();
  gl.attachShader(p, vs); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(p, 0, 'aPos'); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i=0;i<n;i++){ const name = gl.getActiveUniform(p,i).name; u[name] = gl.getUniformLocation(p,name); }
  return { p, u };
}
const P = {}; for (const k in FS) P[k] = program(FS[k]);

const quad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

// ---------- render targets ----------
function target(w, h, internal, format){
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, gl.HALF_FLOAT, null);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.clearColor(0,0,0,1); gl.clear(gl.COLOR_BUFFER_BIT);
  return { tex, fbo, w, h, texel: [1/w, 1/h] };
}
function pair(w, h, i, f){
  const a = target(w,h,i,f), b = target(w,h,i,f);
  return { read: a, write: b, w, h, texel: a.texel, swap(){ const t=this.read; this.read=this.write; this.write=t; } };
}
let vel, prs, div, ink, inkBlur, shapeA, shapeB, shape;
let simW, simH, inkW, inkH;
function allocate(){
  const aspect = canvas.width / canvas.height;
  simH = SIM_RES; simW = Math.round(SIM_RES * aspect);
  inkH = INK_RES; inkW = Math.round(INK_RES * aspect);
  vel = pair(simW, simH, gl.RG16F, gl.RG);
  prs = pair(simW, simH, gl.R16F,  gl.RED);
  div = target(simW, simH, gl.R16F, gl.RED);
  ink = pair(inkW, inkH, gl.R16F, gl.RED);
  inkBlur = pair(inkW, inkH, gl.R16F, gl.RED);
  shapeA = target(simW, simH, gl.R16F, gl.RED);
  shape  = pair(simW, simH, gl.R16F, gl.RED);
}

function bindTex(unit, tex){ gl.activeTexture(gl.TEXTURE0+unit); gl.bindTexture(gl.TEXTURE_2D, tex); return unit; }
function draw(dst){
  if (dst){ gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo); gl.viewport(0,0,dst.w,dst.h); }
  else    { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0,0,canvas.width,canvas.height); }
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// ---------- video texture ----------
const vtex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, vtex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0,0,0,255]));
let hasVideo = 0;
function uploadVideo(){
  if (video.readyState < 2 || !video.videoWidth) return;
  gl.bindTexture(gl.TEXTURE_2D, vtex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.generateMipmap(gl.TEXTURE_2D);
  hasVideo = 1;
}
const tryPlay = () => video.play().catch(()=>{});
tryPlay();
['pointerdown','keydown','touchstart'].forEach(e => addEventListener(e, tryPlay, { once:true }));

// ---------- sizing ----------
let cssW = 0, cssH = 0;
function resize(){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  cssW = innerWidth; cssH = innerHeight;
  const w = Math.round(cssW*dpr), h = Math.round(cssH*dpr);
  if (w === canvas.width && h === canvas.height && vel) return;
  canvas.width = w; canvas.height = h;
  allocate();
}
addEventListener('resize', resize); resize();

// ---------- brush: critically damped spring ----------
const pointer = { x: 0, y: 0, seen: false };
const brush = { x: 0, y: 0, vx: 0, vy: 0, px: 0, py: 0 };
function onMove(e){
  pointer.x = e.clientX; pointer.y = e.clientY;
  if (!pointer.seen){ pointer.seen = true; brush.x = brush.px = e.clientX; brush.y = brush.py = e.clientY; }
}
addEventListener('pointermove', onMove, { passive:true });
addEventListener('pointerdown', onMove, { passive:true });

function stepSpring(dtSec){
  const w = SPRING_K, e = Math.exp(-w*dtSec);
  for (const [p, v, g] of [['x','vx',pointer.x], ['y','vy',pointer.y]]){
    const d = brush[p] - g, tmp = (brush[v] + w*d) * dtSec;
    brush[p] = g + (d + tmp) * e;
    brush[v] = (brush[v] - w*tmp) * e;
  }
}

// ---------- frame ----------
let last = performance.now();
function frame(now){
  const dtSec = Math.min((now - last) / 1000, 1/20); last = now;
  const dt = dtSec * 60;                 // time step in frames (1 at 60fps)
  const aspect = canvas.width / canvas.height;

  uploadVideo();

  if (pointer.seen){
    brush.px = brush.x; brush.py = brush.y;
    stepSpring(dtSec);
    // splat endpoints in height-normalised space, GL y-up
    const ax = brush.px / cssH, ay = 1 - brush.py / cssH;
    const bx = brush.x  / cssH, by = 1 - brush.y  / cssH;
    // per-frame move (normalised by dt so it holds at any refresh rate)
    const mx = (brush.x - brush.px) / dt / cssW * VEL_SCALE;
    const my = -(brush.y - brush.py) / dt / cssH * VEL_SCALE;

    // velocity splat
    gl.useProgram(P.splat.p);
    gl.uniform1f(P.splat.u.uAspect, aspect);
    gl.uniform1f(P.splat.u.uRadius, BRUSH_RADIUS);
    gl.uniform2f(P.splat.u.uA, ax, ay);
    gl.uniform2f(P.splat.u.uB, bx, by);
    gl.uniform1i(P.splat.u.uMode, 0);
    gl.uniform3f(P.splat.u.uValue, mx, my, 0);
    gl.uniform1i(P.splat.u.uSrc, bindTex(0, vel.read.tex));
    draw(vel.write); vel.swap();

    // ink splat
    gl.uniform1i(P.splat.u.uMode, 1);
    gl.uniform3f(P.splat.u.uValue, INK_ADD * dt, 0, 0);
    gl.uniform1f(P.splat.u.uCap, INK_CAP);
    gl.uniform1i(P.splat.u.uSrc, bindTex(0, ink.read.tex));
    draw(ink.write); ink.swap();
  }

  // projection
  gl.useProgram(P.divergence.p);
  gl.uniform2fv(P.divergence.u.uTexel, vel.texel);
  gl.uniform1i(P.divergence.u.uVel, bindTex(0, vel.read.tex));
  draw(div);

  gl.bindFramebuffer(gl.FRAMEBUFFER, prs.read.fbo);       // pressure cleared each frame
  gl.clearColor(0,0,0,1); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.useProgram(P.jacobi.p);
  gl.uniform2fv(P.jacobi.u.uTexel, vel.texel);
  gl.uniform1i(P.jacobi.u.uDiv, bindTex(1, div.tex));
  for (let i=0;i<PRESSURE_ITERS;i++){
    gl.uniform1i(P.jacobi.u.uP, bindTex(0, prs.read.tex));
    draw(prs.write); prs.swap();
  }
  gl.useProgram(P.gradient.p);
  gl.uniform2fv(P.gradient.u.uTexel, vel.texel);
  gl.uniform1i(P.gradient.u.uP, bindTex(0, prs.read.tex));
  gl.uniform1i(P.gradient.u.uVel, bindTex(1, vel.read.tex));
  draw(vel.write); vel.swap();

  // advection (+ per-frame fades)
  gl.useProgram(P.advect.p);
  gl.uniform2f(P.advect.u.uSimTexel, 1/simW, 1/simH);
  gl.uniform1f(P.advect.u.uDt, dt);
  gl.uniform1f(P.advect.u.uFade, Math.pow(VEL_FADE, dt));
  gl.uniform1i(P.advect.u.uVel, bindTex(0, vel.read.tex));
  gl.uniform1i(P.advect.u.uSrc, bindTex(1, vel.read.tex));
  draw(vel.write); vel.swap();

  gl.uniform1f(P.advect.u.uFade, Math.pow(INK_FADE, dt));
  gl.uniform1i(P.advect.u.uVel, bindTex(0, vel.read.tex));
  gl.uniform1i(P.advect.u.uSrc, bindTex(1, ink.read.tex));
  draw(ink.write); ink.swap();

  // ink edge blur: 2x separable, 10px at 448
  gl.useProgram(P.blur.p);
  const inkBlurTex = INK_BLUR_PX * (inkH / INK_RES);
  gl.uniform1f(P.blur.u.uRadius, inkBlurTex);
  let src = ink.read.tex;
  for (let k=0;k<2;k++){
    gl.uniform2f(P.blur.u.uDir, 1/inkW, 0);
    gl.uniform1i(P.blur.u.uSrc, bindTex(0, src));
    draw(inkBlur.write); inkBlur.swap();
    gl.uniform2f(P.blur.u.uDir, 0, 1/inkH);
    gl.uniform1i(P.blur.u.uSrc, bindTex(0, inkBlur.read.tex));
    draw(inkBlur.write); inkBlur.swap();
    src = inkBlur.read.tex;
  }

  // band field for the liquid-glass rim: gaussian of the reveal mask,
  // sigma = BAND/2 so the field climbs 0.5 -> ~0.98 over BAND_PX
  gl.useProgram(P.mask.p);
  gl.uniform1f(P.mask.u.uAt, REVEAL_AT);
  gl.uniform1i(P.mask.u.uInk, bindTex(0, inkBlur.read.tex));
  draw(shapeA);
  gl.useProgram(P.blur.p);
  const bandTex = BAND_PX / cssH * simH;           // band in shape texels
  gl.uniform1f(P.blur.u.uRadius, bandTex);         // blur shader uses sigma = radius/2
  gl.uniform2f(P.blur.u.uDir, 1/simW, 0);
  gl.uniform1i(P.blur.u.uSrc, bindTex(0, shapeA.tex));
  draw(shape.write); shape.swap();
  gl.uniform2f(P.blur.u.uDir, 0, 1/simH);
  gl.uniform1i(P.blur.u.uSrc, bindTex(0, shape.read.tex));
  draw(shape.write); shape.swap();

  // composite
  gl.useProgram(P.composite.p);
  const va = video.videoWidth ? video.videoWidth / video.videoHeight : 16/9;
  const sa = cssW / cssH;
  gl.uniform2f(P.composite.u.uCover, sa > va ? 1 : sa/va, sa > va ? va/sa : 1);
  gl.uniform2f(P.composite.u.uCss, cssW, cssH);
  gl.uniform2f(P.composite.u.uShapeTexel, 1/simW, 1/simH);
  gl.uniform1f(P.composite.u.uAt, REVEAL_AT);
  gl.uniform1f(P.composite.u.uHasVideo, hasVideo);
  gl.uniform1i(P.composite.u.uInk, bindTex(0, inkBlur.read.tex));
  gl.uniform1i(P.composite.u.uShape, bindTex(1, shape.read.tex));
  gl.uniform1i(P.composite.u.uVideo, bindTex(2, vtex));
  draw(null);

  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
})();
