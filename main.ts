// Nonogram solver: exact line DP + belief propagation + agreement/batch decimation
// with backtracking, plus BP-guess + local-search repair fallback.
// Deterministic: fixed seeds, fixed work budgets. Node 22, no dependencies.
// Reads $MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
// Prototype solver: fast line solve + BP + batch decimation with backtracking + DFS finisher
const UNKNOWN=0, FILLED=1, EMPTY=2;
function readPuzzle(text){ const lines=text.trim().split('\n'); const [w,h]=lines[0].split(' ').map(Number); const clue=l=>l.trim()==='0'?[]:l.trim().split(' ').map(Number); return {width:w,height:h,rows:lines.slice(1,1+h).map(clue),cols:lines.slice(1+h,1+h+w).map(clue)}; }
function verify(p, grid){
  const W=p.width,H=p.height;
  const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
  const clueOf=(arr)=>{ const o=[]; let r=0; for(const v of arr){ if(v===FILLED)r++; else if(r){o.push(r);r=0;} } if(r)o.push(r); return o; };
  for(let y=0;y<H;y++){ const row=[]; for(let x=0;x<W;x++) row.push(grid[y*W+x]); if(!same(clueOf(row),p.rows[y])) return false; }
  for(let x=0;x<W;x++){ const col=[]; for(let y=0;y<H;y++) col.push(grid[y*W+x]); if(!same(clueOf(col),p.cols[x])) return false; }
  return true;
}
class LineSolver {
  constructor(maxL, maxK){
    this.fwd=new Float64Array((maxK+1)*(maxL+1));
    this.bwd=new Float64Array((maxK+1)*(maxL+2));
    this.emptyBefore=new Int32Array(maxL+1); this.filledBefore=new Int32Array(maxL+1);
    this.canEmpty=new Uint8Array(maxL); this.fillMark=new Int32Array(maxL+1);
    this.wF=new Float64Array(maxL); this.wE=new Float64Array(maxL); this.logPre=new Float64Array(maxL+1);
  }
  solveLine(line, clue, out){
    const L=line.length, k=clue.length;
    const {fwd,bwd,emptyBefore,filledBefore,canEmpty,fillMark}=this;
    for(let i=0;i<L;i++){ emptyBefore[i+1]=emptyBefore[i]+(line[i]===EMPTY?1:0); filledBefore[i+1]=filledBefore[i]+(line[i]===FILLED?1:0); }
    const W1=L+1;
    for(let i=0;i<=L;i++) fwd[i]= filledBefore[i]===0?1:0;
    for(let j=1;j<=k;j++) fwd[j*W1]=0;
    for(let j=1;j<=k;j++){ const len=clue[j-1]; const base=j*W1, prev=(j-1)*W1;
      for(let i=1;i<=L;i++){ let ok= fwd[base+i-1]===1 && line[i-1]!==FILLED;
        const s=i-len;
        if(!ok && s>=0 && emptyBefore[i]-emptyBefore[s]===0){
          if(j===1) ok= fwd[s]===1;
          else ok= s>=1 && line[s-1]!==FILLED && fwd[prev+s-1]===1;
        }
        fwd[base+i]= ok?1:0; } }
    if(fwd[k*W1+L]!==1) return false;
    const W2=L+2;
    for(let i=0;i<=L;i++) bwd[k*W2+i]= filledBefore[L]-filledBefore[i]===0?1:0;
    for(let j=0;j<k;j++) bwd[j*W2+L]=0;
    for(let j=k-1;j>=0;j--){ const len=clue[j]; const base=j*W2, next=(j+1)*W2;
      for(let i=L-1;i>=0;i--){ let ok= line[i]!==FILLED && bwd[base+i+1]===1;
        const e=i+len;
        if(!ok && e<=L && emptyBefore[e]-emptyBefore[i]===0){
          if(j===k-1) ok= bwd[k*W2+e]===1;
          else ok= e<L && line[e]!==FILLED && bwd[next+e+1]===1;
        }
        bwd[base+i]= ok?1:0; } }
    canEmpty.fill(0);
    for(let c=0;c<L;c++){ if(line[c]===FILLED) continue;
      for(let j=0;j<=k;j++){ if(fwd[j*W1+c]===1 && bwd[j*W2+c+1]===1){ canEmpty[c]=1; break; } } }
    fillMark.fill(0);
    for(let j=0;j<k;j++){ const len=clue[j];
      for(let s=0;s+len<=L;s++){ if(emptyBefore[s+len]-emptyBefore[s]!==0) continue;
        const left= j===0 ? fwd[s]===1 : s>=1 && line[s-1]!==FILLED && fwd[j*W1+s-1]===1;
        if(!left) continue;
        const e=s+len;
        const right= j===k-1 ? bwd[k*W2+e]===1 : e<L && line[e]!==FILLED && bwd[(j+1)*W2+e+1]===1;
        if(!right) continue;
        fillMark[s]++; fillMark[e]--; } }
    let run=0;
    for(let c=0;c<L;c++){ run+=fillMark[c]; const f=run>0, e=canEmpty[c]===1;
      if(!f && !e) return false;
      out[c]= f&&e?UNKNOWN:(f?FILLED:EMPTY); }
    return true;
  }
  linePost(line, clue, prior){
    const L=line.length, k=clue.length;
    const {fwd,bwd,wF,wE,logPre}=this;
    for(let i=0;i<L;i++){ if(line[i]===FILLED){wF[i]=1;wE[i]=0;} else if(line[i]===EMPTY){wF[i]=0;wE[i]=1;} else {wF[i]=prior[i]; wE[i]=1-prior[i];} }
    logPre[0]=0; for(let i=0;i<L;i++) logPre[i+1]=logPre[i]+(wF[i]<=0?-1e9:Math.log(wF[i]));
    const W1=L+1;
    fwd[0]=1; for(let i=1;i<=L;i++) fwd[i]=fwd[i-1]*wE[i-1];
    for(let j=1;j<=k;j++) fwd[j*W1]=0;
    for(let j=1;j<=k;j++){ const len=clue[j-1]; const base=j*W1, prev=(j-1)*W1;
      for(let i=1;i<=L;i++){ let v=fwd[base+i-1]*wE[i-1];
        const s=i-len;
        if(s>=0){ const d=logPre[i]-logPre[s]; if(d>-1e8){ const pf=Math.exp(d);
          if(j===1) v+=fwd[s]*pf; else if(s>=1) v+=fwd[prev+s-1]*wE[s-1]*pf; } }
        fwd[base+i]=v; } }
    const tot=fwd[k*W1+L]; if(!(tot>0)||!isFinite(tot)) return null;
    const W2=L+2;
    bwd[k*W2+L]=1; for(let i=L-1;i>=0;i--) bwd[k*W2+i]=bwd[k*W2+i+1]*wE[i];
    for(let j=0;j<k;j++) bwd[j*W2+L]=0;
    for(let j=k-1;j>=0;j--){ const len=clue[j]; const base=j*W2, next=(j+1)*W2;
      for(let i=L-1;i>=0;i--){ let v=bwd[base+i+1]*wE[i];
        const e=i+len;
        if(e<=L){ const d=logPre[e]-logPre[i]; if(d>-1e8){ const pf=Math.exp(d);
          if(j===k-1) v+=bwd[k*W2+e]*pf; else if(e<L) v+=bwd[next+e+1]*wE[e]*pf; } }
        bwd[base+i]=v; } }
    const out=new Float64Array(L); const diff=new Float64Array(L+1);
    for(let j=0;j<k;j++){ const len=clue[j];
      for(let s=0;s+len<=L;s++){ const d=logPre[s+len]-logPre[s]; if(d<=-1e8) continue; const pf=Math.exp(d);
        const left=j===0?fwd[s]:(s>=1?fwd[j*W1+s-1]*wE[s-1]:0);
        if(!left) continue;
        const e=s+len, right=j===k-1?bwd[k*W2+e]:(e<L?bwd[(j+1)*W2+e+1]*wE[e]:0);
        if(!right) continue;
        const w=left*pf*right/tot; diff[s]+=w; diff[e]-=w; } }
    let acc=0; for(let c=0;c<L;c++){ acc+=diff[c]; out[c]=acc; }
    return out;
  }
}
class Solver {
  constructor(p){
    this.p=p; this.W=p.width; this.H=p.height; this.N=p.width*p.height;
    const maxL=Math.max(p.width,p.height);
    let maxK=0; for(const c of [...p.rows,...p.cols]) maxK=Math.max(maxK,c.length);
    this.ls=new LineSolver(maxL,maxK);
    this.rowBuf=new Int8Array(this.W); this.rowOut=new Int8Array(this.W);
    this.colBuf=new Int8Array(this.H); this.colOut=new Int8Array(this.H);
    this.work=0;
    this.nodes=0;
    this.dfsComplete=true;
  }
  lineSolve(grid, dirtyRows=null, dirtyCols=null){
    const {p,W,H}=this; const ls=this.ls;
    const rowDirty=dirtyRows??new Uint8Array(H).fill(1);
    const colDirty=dirtyCols??new Uint8Array(W).fill(1);
    for(let more=true; more; ){
      more=false;
      for(let y=0;y<H;y++){ if(!rowDirty[y]) continue; rowDirty[y]=0;
        let unk=0; for(let x=0;x<W;x++){ this.rowBuf[x]=grid[y*W+x]; if(this.rowBuf[x]===UNKNOWN) unk++; }
        if(unk===0) continue;
        this.work++;
        if(!ls.solveLine(this.rowBuf,p.rows[y],this.rowOut)) return 'contradiction';
        for(let x=0;x<W;x++) if(this.rowOut[x]!==this.rowBuf[x]){ grid[y*W+x]=this.rowOut[x]; colDirty[x]=1; more=true; }
      }
      for(let x=0;x<W;x++){ if(!colDirty[x]) continue; colDirty[x]=0;
        let unk=0; for(let y=0;y<H;y++){ this.colBuf[y]=grid[y*W+x]; if(this.colBuf[y]===UNKNOWN) unk++; }
        if(unk===0) continue;
        this.work++;
        if(!ls.solveLine(this.colBuf,p.cols[x],this.colOut)) return 'contradiction';
        for(let y=0;y<H;y++) if(this.colOut[y]!==this.colBuf[y]){ grid[y*W+x]=this.colOut[y]; rowDirty[y]=1; more=true; }
      }
    }
    for(let i=0;i<grid.length;i++) if(grid[i]===UNKNOWN) return 'stuck';
    return verify(p,grid)?'solved':'contradiction';
  }
  countUnknown(grid){ let n=0; for(const c of grid) if(c===UNKNOWN) n++; return n; }
  runBP(grid, msgR, msgC, iters, damp=0.5){
    const {p,W,H}=this; const ls=this.ls;
    const rowKnown=new Int8Array(W), colKnown=new Int8Array(H);
    const rowPrior=new Float64Array(W), colPrior=new Float64Array(H);
    const clamp=(v,lo,hi)=>v<lo?lo:v>hi?hi:v;
    const logit=v=>{ v=clamp(v,1e-6,1-1e-6); return Math.log(v/(1-v)); };
    const sig=l=>1/(1+Math.exp(-clamp(l,-30,30)));
    for(let it=0; it<iters; it++){
      let maxCh=0;
      for(let y=0;y<H;y++){
        for(let x=0;x<W;x++){ rowKnown[x]=grid[y*W+x]; rowPrior[x]=clamp(msgC[y*W+x],1e-3,1-1e-3); }
        const post=ls.linePost(rowKnown,p.rows[y],rowPrior);
        if(!post) return null;
        for(let x=0;x<W;x++){ if(grid[y*W+x]!==0) continue;
          const nl=damp*logit(msgR[y*W+x])+(1-damp)*(logit(post[x])-logit(rowPrior[x]));
          const nv=sig(nl); const ch=Math.abs(nv-msgR[y*W+x]); if(ch>maxCh)maxCh=ch; msgR[y*W+x]=nv; }
      }
      for(let x=0;x<W;x++){
        for(let y=0;y<H;y++){ colKnown[y]=grid[y*W+x]; colPrior[y]=clamp(msgR[y*W+x],1e-3,1-1e-3); }
        const post=ls.linePost(colKnown,p.cols[x],colPrior);
        if(!post) return null;
        for(let y=0;y<H;y++){ if(grid[y*W+x]!==0) continue;
          const nl=damp*logit(msgC[y*W+x])+(1-damp)*(logit(post[y])-logit(colPrior[y]));
          const nv=sig(nl); const ch=Math.abs(nv-msgC[y*W+x]); if(ch>maxCh)maxCh=ch; msgC[y*W+x]=nv; }
      }
      if(it>=4 && maxCh<0.005) break;
    }
    const belief=new Float64Array(this.N);
    for(let i=0;i<this.N;i++){ if(grid[i]===FILLED){belief[i]=1;continue;} if(grid[i]===EMPTY){belief[i]=0;continue;}
      const r=msgR[i],c=msgC[i]; belief[i]=r*c/(r*c+(1-r)*(1-c)+1e-300); }
    return belief;
  }
  probe(grid, maxCells=400){
    const {W,H}=this;
    const cells=[];
    for(let i=0;i<this.N;i++) if(grid[i]===UNKNOWN) cells.push(i);
    if(cells.length>maxCells){
      const rowU=new Int32Array(H), colU=new Int32Array(W);
      for(let y=0;y<H;y++)for(let x=0;x<W;x++) if(grid[y*W+x]===UNKNOWN){rowU[y]++;colU[x]++;}
      cells.sort((a,b)=>Math.min(rowU[(a/W)|0],colU[a%W])-Math.min(rowU[(b/W)|0],colU[b%W]));
      cells.length=maxCells;
    }
    for(const cell of cells){
      if(grid[cell]!==UNKNOWN) continue;
      const results=[];
      for(const v of [FILLED,EMPTY]){
        const g=grid.slice(); g[cell]=v;
        const dr=new Uint8Array(H), dc=new Uint8Array(W); dr[(cell/W)|0]=1; dc[cell%W]=1;
        const st=this.lineSolve(g,dr,dc);
        results.push({st,g});
        if(st==='solved') { grid.set(g); return 'solved'; }
      }
      if(results[0].st==='contradiction'&&results[1].st==='contradiction') return 'contradiction';
      if(results[0].st==='contradiction'){ grid.set(results[1].g); }
      else if(results[1].st==='contradiction'){ grid.set(results[0].g); }
      else {
        let changed=false;
        for(let i=0;i<this.N;i++) if(grid[i]===UNKNOWN && results[0].g[i]!==UNKNOWN && results[0].g[i]===results[1].g[i]){ grid[i]=results[0].g[i]; changed=true; }
        if(changed){ const st=this.lineSolve(grid); if(st!=='stuck') return st; }
      }
    }
    return this.lineSolve(grid);
  }
  branchCell(grid, belief){
    const {W,H}=this;
    let best=-1, bestCount=Infinity;
    for(let y=0;y<H;y++){ let n=0, first=-1; for(let x=0;x<W;x++) if(grid[y*W+x]===UNKNOWN){ n++; if(first<0) first=y*W+x; } if(n>0&&n<bestCount){bestCount=n;best=first;} }
    for(let x=0;x<W;x++){ let n=0, first=-1; for(let y=0;y<H;y++) if(grid[y*W+x]===UNKNOWN){ n++; if(first<0) first=y*W+x; } if(n>0&&n<bestCount){bestCount=n;best=first;} }
    if(!belief) return best;
    const y=(best/W)|0, x=best%W;
    let cell=best, worst=-1;
    for(let xx=0;xx<W;xx++){ const i=y*W+xx; if(grid[i]===UNKNOWN){ const u=0.5-Math.abs(belief[i]-0.5); if(u>worst){worst=u;cell=i;} } }
    for(let yy=0;yy<H;yy++){ const i=yy*W+x; if(grid[i]===UNKNOWN){ const u=0.5-Math.abs(belief[i]-0.5); if(u>worst){worst=u;cell=i;} } }
    return cell;
  }
  dfs(grid, belief, nodeBudget){
    this.dfsComplete=true;
    const stack=[grid.slice()];
    let nodes=0;
    while(stack.length){
      const g=stack.pop();
      nodes++;
      if(nodes>nodeBudget){ this.dfsComplete=false; return null; }
      const st=this.lineSolve(g);
      if(st==='contradiction') continue;
      if(st==='solved') return g;
      const cell=this.branchCell(g, belief);
      const order= belief && belief[cell]<0.5 ? [EMPTY,FILLED] : [FILLED,EMPTY];
      for(let k=order.length-1;k>=0;k--){ const gg=g.slice(); gg[cell]=order[k]; stack.push(gg); }
    }
    return null;
  }
}
function mulberry32(seed){ let a=seed>>>0; return function(){ a|=0; a=(a+0x6D2B79F5)|0; let t=Math.imul(a^(a>>>15),1|a); t=(t+Math.imul(t^(t>>>7),61|t))^t; return ((t^(t>>>14))>>>0)/4294967296; }; }

// Local search for nonograms: energy = sum of per-line min-flips distances.
// Per-line fwd/bwd min-plus tables are cached; evaluating a flip is O(k) via forced distances.
// Steepest-descent over all cells of a violated line + WalkSAT noise. Deterministic (seeded RNG).
const INF = 1e9;
class LS {
  constructor(p){
    this.p=p; this.W=p.width; this.H=p.height;
    let maxK=0; for(const c of [...p.rows,...p.cols]) maxK=Math.max(maxK,c.length);
    this.maxK=maxK;
    this.grid=new Int8Array(p.width*p.height); // 1 filled, 2 empty
    this.rows=[]; this.cols=[];
    for(let y=0;y<p.height;y++) this.rows.push(this.makeLine(p.width, p.rows[y]));
    for(let x=0;x<p.width;x++) this.cols.push(this.makeLine(p.height, p.cols[x]));
  }
  makeLine(L, clue){
    const k=clue.length;
    return { L, k, clue, cells:new Uint8Array(L), fwd:new Int32Array((k+1)*(L+1)), bwd:new Int32Array((k+1)*(L+2)), pf:new Int32Array(L+1), dist:0 };
  }
  // recompute fwd/bwd/pf/dist for a line from its cells (0/1)
  recompute(ln){
    const {L,k,clue,cells,fwd,bwd,pf}=ln; const W=L+1;
    pf[0]=0; for(let i=0;i<L;i++) pf[i+1]=pf[i]+(cells[i]?0:1);
    const cE=(i)=>cells[i]?1:0, cF=(i)=>cells[i]?0:1;
    fwd[0]=0; for(let i=1;i<=L;i++) fwd[i]=fwd[i-1]+cE(i-1);
    for(let j=1;j<=k;j++) fwd[j*W]=INF;
    for(let j=1;j<=k;j++){ const len=clue[j-1]; const base=j*W, prev=(j-1)*W;
      for(let i=1;i<=L;i++){ let v=fwd[base+i-1]+cE(i-1);
        const s=i-len;
        if(s>=0){ let c=INF;
          if(j===1) c=fwd[s];
          else if(s>=1) c=fwd[prev+s-1]+cE(s-1);
          if(c<INF){ c+= pf[i]-pf[s]; if(c<v) v=c; }
        }
        fwd[base+i]=v; } }
    ln.dist=fwd[k*W+L];
    const W2=L+2;
    bwd[k*W2+L]=0; for(let i=L-1;i>=0;i--) bwd[k*W2+i]=bwd[k*W2+i+1]+cE(i);
    for(let j=0;j<k;j++) bwd[j*W2+L]=INF;
    for(let j=k-1;j>=0;j--){ const len=clue[j]; const base=j*W2, next=(j+1)*W2;
      for(let i=L-1;i>=0;i--){ let v=bwd[base+i+1]+cE(i);
        const e=i+len;
        if(e<=L){ let c=INF;
          if(j===k-1) c=bwd[k*W2+e];
          else if(e<L) c=bwd[next+e+1]+cE(e);
          if(c<INF){ c+= pf[e]-pf[i]; if(c<v) v=c; }
        }
        bwd[base+i]=v; } }
  }
  // min Hamming(old grid line, arrangement) subject to cell c == val (val 0 empty / 1 filled)
  forced(ln, c, val){
    const {L,k,clue,cells,fwd,bwd,pf}=ln; const W=L+1, W2=L+2;
    const cE=(i)=>cells[i]?1:0;
    if(val===0){
      let best=INF;
      for(let j=0;j<=k;j++){
        const left=fwd[j*W+c];
        const right=bwd[j*W2+c+1];
        if(left<INF && right<INF){ const v=left+cE(c)+right; if(v<best)best=v; }
      }
      return best;
    }
    let best=INF;
    for(let j=0;j<k;j++){ const len=clue[j];
      for(let s=c-len+1; s<=c; s++){ if(s<0) continue; const e=s+len; if(e>L) continue;
        const left= j===0?fwd[s]:(s>=1?fwd[j*W+s-1]+cE(s-1):INF);
        if(left>=INF) continue;
        const right= j===k-1?bwd[k*W2+e]:(e<L?bwd[(j+1)*W2+e+1]+cE(e):INF);
        if(right>=INF) continue;
        const v=left+(pf[e]-pf[s])+right; if(v<best)best=v;
      }
    }
    return best;
  }
  // distance of the line after flipping cell c (current value flips)
  flippedDist(ln, c){
    const cur=ln.cells[c];
    const fNew=this.forced(ln, c, cur?0:1);
    const fOld=this.forced(ln, c, cur?1:0);
    return Math.min(fNew-1, fOld+1);
  }
  // init from random valid rows (sampled via counting DP)
  initRandom(rng){
    const {W,H,p}=this;
    for(let y=0;y<H;y++){
      const row=this.sampleRow(p.rows[y], rng);
      for(let x=0;x<W;x++){ this.grid[y*W+x]=row[x]; this.rows[y].cells[x]=row[x]===1?1:0; }
    }
    for(let x=0;x<W;x++){ for(let y=0;y<H;y++) this.cols[x].cells[y]=this.grid[y*W+x]===1?1:0; }
    for(const ln of this.rows) this.recompute(ln);
    for(const ln of this.cols) this.recompute(ln);
  }
  initFromGrid(grid01){ // grid01: Int8Array 0/1 (or 1/2) length W*H
    const {W,H}=this;
    for(let y=0;y<H;y++) for(let x=0;x<W;x++){ const v=grid01[y*W+x]; this.grid[y*W+x]= v===1?1:2; this.rows[y].cells[x]= v===1?1:0; }
    for(let x=0;x<W;x++) for(let y=0;y<H;y++) this.cols[x].cells[y]=this.grid[y*W+x]===1?1:0;
    for(const ln of this.rows) this.recompute(ln);
    for(const ln of this.cols) this.recompute(ln);
  }
  sampleRow(clue, rng){
    const W=this.W, k=clue.length;
    const cnt=new Float64Array((k+1)*(W+1));
    for(let i=0;i<=W;i++) cnt[i]=1;
    for(let j=1;j<=k;j++){ const len=clue[j-1];
      for(let i=1;i<=W;i++){ let v=cnt[j*(W+1)+i-1];
        const s=i-len;
        if(s>=0){ if(j===1) v+=cnt[s]; else if(s>=1) v+=cnt[(j-1)*(W+1)+s-1]; }
        cnt[j*(W+1)+i]=v; } }
    const row=new Int8Array(W).fill(2);
    let j=k, i=W;
    while(j>0){
      const len=clue[j-1];
      const emptyW=cnt[j*(W+1)+i-1];
      const s=i-len; let blockW=0;
      if(s>=0){ if(j===1) blockW=cnt[s]; else if(s>=1) blockW=cnt[(j-1)*(W+1)+s-1]; }
      const tot=emptyW+blockW;
      if(tot<=0) break;
      if(rng()*tot < emptyW){ i--; }
      else { for(let t=s;t<i;t++) row[t]=1; i=s-1; j--; }
    }
    return row;
  }
  totalE(){ let e=0; for(const ln of this.rows) e+=ln.dist; for(const ln of this.cols) e+=ln.dist; return e; }
  // one run of local search; returns {E, steps}
  search(seed=1, maxSteps=100000, noise=0.15, tStart=0.5){
    const rng=mulberry32(seed);
    const {W,H}=this;
    let E=this.totalE();
    if(E===0) return {E, steps:0};
    for(let step=0; step<maxSteps; step++){
      if(E===0) return {E, steps:step};
      // pick a violated line at random
      let isRow, idx;
      for(let t=0;t<20;t++){
        if(rng()<0.5){ const y=Math.floor(rng()*H); if(this.rows[y].dist>0){ isRow=true; idx=y; break; } }
        else { const x=Math.floor(rng()*W); if(this.cols[x].dist>0){ isRow=false; idx=x; break; } }
      }
      if(idx===undefined){ // no violated line found by sampling (shouldn't happen if E>0)
        if(rng()<0.5){ isRow=true; idx=Math.floor(rng()*H); } else { isRow=false; idx=Math.floor(rng()*W); }
      }
      const ln= isRow?this.rows[idx]:this.cols[idx];
      const L=ln.L;
      let bestDE=INF, bestCells=[];
      if(rng()<noise){
        // random flip in the line
        const c=Math.floor(rng()*L);
        bestCells=[c]; bestDE=null;
      } else {
        for(let c=0;c<L;c++){
          const y= isRow?idx:c, x= isRow?c:idx;
          const ndR=this.flippedDist(this.rows[y], x);
          const ndC=this.flippedDist(this.cols[x], y);
          const dE=(ndR+ndC)-(this.rows[y].dist+this.cols[x].dist);
          if(dE<bestDE){ bestDE=dE; bestCells=[c]; }
          else if(dE===bestDE){ bestCells.push(c); }
        }
      }
      const c=bestCells[Math.floor(rng()*bestCells.length)];
      const y= isRow?idx:c, x= isRow?c:idx;
      const ndR=this.flippedDist(this.rows[y], x);
      const ndC=this.flippedDist(this.cols[x], y);
      const dE=(ndR+ndC)-(this.rows[y].dist+this.cols[x].dist);
      const T=tStart*(1-step/maxSteps)+0.01;
      if(dE<=0 || rng()<Math.exp(-dE/Math.max(T,0.01))){
        // apply flip
        this.grid[y*W+x]= this.grid[y*W+x]===1?2:1;
        this.rows[y].cells[x]^=1;
        this.cols[x].cells[y]^=1;
        this.recompute(this.rows[y]);
        this.recompute(this.cols[x]);
        E=this.totalE();
      }
    }
    return {E:this.totalE(), steps:maxSteps};
  }
}

// Try all pairs of flips within the suspect region (cells in violated lines).
// Returns true if E reaches 0 (grid updated), else false. Deterministic.
function tryPairs(ls, maxPairs=200000){
  const {W,H}=ls;
  const suspect=[];
  const inSuspect=new Uint8Array(W*H);
  for(let y=0;y<H;y++) if(ls.rows[y].dist>0) for(let x=0;x<W;x++){ if(!inSuspect[y*W+x]){ inSuspect[y*W+x]=1; suspect.push([y,x]); } }
  for(let x=0;x<W;x++) if(ls.cols[x].dist>0) for(let y=0;y<H;y++){ if(!inSuspect[y*W+x]){ inSuspect[y*W+x]=1; suspect.push([y,x]); } }
  if(suspect.length===0) return ls.totalE()===0;
  let E=ls.totalE();
  const applyFlip=(y,x)=>{
    ls.grid[y*W+x]= ls.grid[y*W+x]===1?2:1;
    ls.rows[y].cells[x]^=1; ls.cols[x].cells[y]^=1;
    ls.recompute(ls.rows[y]); ls.recompute(ls.cols[x]);
  };
  const pairE=(y1,x1,y2,x2)=>{
    // E after flipping both (assumes neither flipped yet); compute via sequential evaluation
    const ndR1=ls.flippedDist(ls.rows[y1], x1), ndC1=ls.flippedDist(ls.cols[x1], y1);
    const d1=(ndR1+ndC1)-(ls.rows[y1].dist+ls.cols[x1].dist);
    return E+d1; // only first flip; caller applies then evaluates second
  };
  // First: single flips already handled by search; here try pairs: apply c1, evaluate all c2
  for(let i=0;i<suspect.length;i++){
    const [y1,x1]=suspect[i];
    applyFlip(y1,x1);
    const E1=ls.totalE();
    if(E1===0) return true;
    for(let j=0;j<suspect.length;j++){
      if(j===i) continue;
      const [y2,x2]=suspect[j];
      const ndR=ls.flippedDist(ls.rows[y2], x2), ndC=ls.flippedDist(ls.cols[x2], y2);
      const E2=E1+(ndR+ndC)-(ls.rows[y2].dist+ls.cols[x2].dist);
      if(E2===0){ applyFlip(y2,x2); return true; }
    }
    applyFlip(y1,x1); // undo
  }
  return false;
}

// ---- driver: decimation with backtracking, then BP-guess + local search ----
function bpGuess(p, iters){
  const S = new Solver(p); const N = S.N;
  const msgR = new Float64Array(N).fill(0.5), msgC = new Float64Array(N).fill(0.5);
  const belief = S.runBP(new Int8Array(N), msgR, msgC, iters, 0.5);
  if(!belief) return null;
  const g = new Int8Array(N);
  for(let i=0;i<N;i++) g[i] = belief[i] > 0.5 ? 1 : 0;
  return g;
}
function decimate(p){
  const S = new Solver(p); const N = S.N;
  const TH = 0.45, CAP = 200, MAXBT = 40;
  let backtracks = 0;
  function rec(grid, msgR, msgC, depth){
    const g = grid.slice(); const mr = msgR.slice(), mc = msgC.slice();
    while(true){
      const st = S.lineSolve(g);
      if(st === 'solved') return g;
      if(st === 'contradiction') return null;
      const belief = S.runBP(g, mr, mc, depth === 0 ? 25 : 15, 0.5);
      if(!belief) return null;
      const cand = [];
      for(let i=0;i<N;i++) if(g[i] === UNKNOWN){ const b = belief[i]; cand.push([Math.abs(b - 0.5), i, b]); }
      cand.sort((a, b) => b[0] - a[0]);
      if(cand[0][0] < 0.30){
        const sol = S.dfs(g, belief, 20000);
        if(sol) return sol;
        return null;
      }
      const batch = [];
      for(const [c, i, b] of cand){ if(c < TH || batch.length >= CAP) break; batch.push({ i, val: b > 0.5 ? FILLED : EMPTY, conf: c, b }); }
      if(batch.length === 0) batch.push({ i: cand[0][1], val: cand[0][2] > 0.5 ? FILLED : EMPTY, conf: cand[0][0], b: cand[0][2] });
      const attempts = [batch];
      const sortedByConf = [...batch].sort((a, b) => a.conf - b.conf);
      for(let f = 0; f < Math.min(3, sortedByConf.length); f++){
        const alt = batch.map(cell => ({ ...cell }));
        const target = sortedByConf[f];
        const idx = alt.findIndex(c => c.i === target.i);
        alt[idx] = { ...alt[idx], val: alt[idx].val === FILLED ? EMPTY : FILLED };
        attempts.push(alt);
      }
      for(const att of attempts){
        if(backtracks > MAXBT) return null;
        const g2 = g.slice();
        for(const cell of att) g2[cell.i] = cell.val;
        const chk = S.lineSolve(g2);
        if(chk === 'contradiction'){ backtracks++; continue; }
        if(chk === 'solved') return g2;
        const solved = rec(g2, mr, mc, depth + 1);
        if(solved) return solved;
        backtracks++;
      }
      return null;
    }
  }
  return rec(new Int8Array(N), new Float64Array(N).fill(0.5), new Float64Array(N).fill(0.5), 0);
}
function bpLocalSearch(p){
  const guess = bpGuess(p, 30);
  if(!guess) return null;
  for(const [seed, steps, noise] of [[1, 25000, 0.15], [2, 25000, 0.3]]){
    const ls = new LS(p); ls.initFromGrid(guess);
    const r = ls.search(seed, steps, noise);
    if(r.E === 0){
      const out = new Int8Array(p.width * p.height);
      for(let i=0;i<out.length;i++) out[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
      return out;
    }
    if(r.E > 0 && r.E <= 12){
      if(tryPairs(ls)){
        const out = new Int8Array(p.width * p.height);
        for(let i=0;i<out.length;i++) out[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
        return out;
      }
    }
  }
  return null;
}
function solvePuzzle(p){
  const S = new Solver(p);
  const grid = new Int8Array(S.N);
  if(S.lineSolve(grid) === 'solved') return grid;
  const dec = decimate(p);
  if(dec) return dec;
  const lsSol = bpLocalSearch(p);
  if(lsSol) return lsSol;
  const g2 = new Int8Array(S.N);
  new Solver(p).lineSolve(g2);
  return g2;
}
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const START = Date.now();
for(const id of readdirSync(INPUT).sort()){
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const p = readPuzzle(text);
  const sol = solvePuzzle(p);
  const rows = [];
  for(let y = 0; y < p.height; y++){
    let line = '';
    for(let x = 0; x < p.width; x++) line += sol[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
