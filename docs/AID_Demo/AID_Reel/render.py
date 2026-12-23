"""Local AID demo renderer. Python 3.9+, Pillow, FFmpeg with libx264."""
import csv, math, shutil, subprocess, sys, textwrap, functools
from pathlib import Path
from datetime import datetime
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Install Pillow in your Python 3 environment, then retry.")
root=Path(__file__).resolve().parent
ff=shutil.which('ffmpeg')
if not ff: sys.exit('FFmpeg was not found on PATH.')
N='#061A3B'; A='#BDCEE4'; W='#FFFFFF'
@functools.lru_cache(None)
def font(size,style):
    name=['Arial','Arial Bold','Georgia Bold'][style]
    path=Path('/System/Library/Fonts/Supplemental')/(name+'.ttf')
    return ImageFont.truetype(str(path) if path.exists() else ['DejaVuSans.ttf','DejaVuSans-Bold.ttf','DejaVuSerif-Bold.ttf'][style],size)
def put(x,y,width,s,size,style=1,color=W,lines=1):
    if not s: return
    for z in range(size,17,-1):
        f=font(z,style); parts=['']
        for word in s.split():
            trial=(parts[-1]+' '+word).strip()
            if parts[-1] and f.getlength(trial)>width:parts.append(word)
            else:parts[-1]=trial
        if len(parts)<=lines and all(f.getlength(p)<=width for p in parts):
            for j,p in enumerate(parts):d.text((x,y+round(j*z*1.26)),p,fill=color,font=f,anchor='lt')
            return
    raise ValueError('Shorten this text: '+s)
def number(s):
    x=float(s.replace(',','.'))
    if not math.isfinite(x) or x<0:raise ValueError('Invalid timing '+s)
    return round(x*24)
def read():
    with open(root/'Banner_text.csv',encoding='utf-8-sig',newline='') as f:
        dialect=csv.Sniffer().sniff(f.readline(),delimiters=',;\t');f.seek(0)
        rows=list(csv.reader(f,dialect))
    if len(rows[0])<10 or rows[0][1]!='Filename':raise ValueError('Keep the original CSV column order and header.')
    groups={}
    for n,row in enumerate(rows[1:],2):
        if not any(row): continue
        if len(row)!=len(rows[0]):raise ValueError(f'Check the number of cells on CSV row {n}.')
        _,name,duration,start,end,part,chapter,head,annotation,badge=map(str.strip,row[:10])
        if not name or Path(name).name!=name:raise ValueError('Invalid clip name on row '+str(n))
        ident=name.split('_')[0]
        if not (root/'Clean'/name).is_file(): raise ValueError('Missing Clean/'+name)
        if name in groups and name!=list(groups)[-1]:raise ValueError('Keep rows for '+name+' together.')
        g=groups.setdefault(name,[])
        length=number(duration);begin=number(start);stop=number(end)
        if length<1 or stop<=begin or (g and length!=g[0][0]):raise ValueError('Check duration and caption times on row '+str(n))
        if (g and g[-1][2]!=begin) or (not g and begin!=0):raise ValueError('Caption times must be continuous on row '+str(n))
        g.append((length,begin,stop,part,chapter,head,annotation,badge))
    if not groups:raise ValueError('No clips found.')
    return groups
def overlay(ident,row):
    global d
    _,_,_,part,chapter,heading,annotation,badge=row
    im=Image.new('RGBA',(1920,1080));d=ImageDraw.Draw(im)
    if ident in ('00','17'):
        d.rectangle((0,240,1100,840),fill=N)
        put(97,294 if ident=='00' else 350,980,heading,82 if ident=='00' else 76,2,W,2)
        if ident=='00' and '. ' in annotation:
            one,two=annotation.split('. ',1)
            put(102,613,980,one+'.',49,1,W)
            put(102,695,980,two,46,0,A,2)
        else:put(102,614 if ident=='00' else 679,977,annotation,46,1,A,3)
    elif ident=='01B':
        labels=[s.strip() for s in annotation.split('|')]
        if len(labels)!=4 or not all(labels):
            raise ValueError('01B needs four options separated by | in Annotation.')
        put(108,115,1690,chapter.upper(),28,1,A)
        put(102,191,1700,heading,88,2)
        for j,label in enumerate(labels):
            x=108+880*(j%2)
            y=361+301*(j//2)
            d.rectangle((x,y,x+800,y+3),fill='#536F92')
            x0,y0=x+3,y+54
            def stroke(*points):
                d.line([(x0+a,y0+b) for a,b in points],fill=A,width=5,joint='curve')
            if j==0:
                for side in (-1,1):
                    stroke((36,15),(36+side*13,8),(36+side*34,6),
                           (36+side*34,54),(36+side*13,56),(36,63),(36,15))
            elif j==1:
                stroke((44,61),(3,61),(3,3),(50,3),(50,22))
                stroke((13,17),(39,17))
                stroke((13,29),(25,29))
                d.ellipse((x0+30,y0+25,x0+60,y0+55),outline=A,width=5)
                stroke((55,50),(70,65))
            elif j==2:
                d.arc((x0+14,y0+1,x0+58,y0+45),125,415,fill=A,width=5)
                stroke((24,39),(28,50),(44,50),(48,39))
                stroke((28,60),(44,60))
                stroke((0,23),(8,23))
                stroke((64,23),(72,23))
            else:
                d.ellipse((x0+3,y0,x0+69,y0+66),outline=A,width=5)
                stroke((52,16),(43,40),(20,50),(29,26),(52,16))
            prefix,sep,title=label.partition(':')
            if sep:put(x+104,y+70,690,prefix.strip(),33,1,A)
            put(x,y+151,801,title.strip() if sep else label,54,1,W)
    elif ident in ('01','06','09','13'):
        d.rectangle((0,0,1919,1079),fill=N)
        put(108,134,1670,'ACTIONABLE INSIGHT DISCOVERY     /     AID',28,1,A)
        put(102,355,1550,'Part '+part+' of 4',40,1,A)
        put(98,434,1700,heading,93,2)
        put(107,596,1700,annotation,42,0,W,3)
        for j,lab in enumerate(chapters,1):
            x=106+(j-1)*435
            d.rectangle((x,819,x+403,826),fill=W if str(j)==part else '#324966')
            put(x,861,406,f'{j:02}   {lab}',30,1,W if str(j)==part else '#A6B8CE')
    else:
        d.rectangle((0,920,1919,1079),fill=N)
        put(47,949,332,'PART  '+part+'  /  4',24,1,A)
        put(46,999,335,chapter,32)
        d.line((404,949,404,1050),fill='#617892',width=2)
        put(450,946,1100,heading,34)
        put(450,1007,1410,annotation,33,0,'#DBE5F3')
        put(1580,951,296,badge,23,1,A)
    return im
def run(args):
    subprocess.run([ff,'-nostdin','-loglevel','error','-n']+list(map(str,args)),check=True,cwd=out)
def main():
    global out,chapters
    groups=read()
    chapters=['Entry options','Feature generation','Evaluation','What is recorded']
    for name,g in groups.items():
        if name[:2] in ('01','06','09','13') and g[0][3] in ['1','2','3','4']:chapters[int(g[0][3])-1]=g[0][5]
    out=root/('Rendered_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    (out/'Clips').mkdir(parents=True);(out/'Banners').mkdir()
    shutil.copy(root/'Banner_text.csv',out)
    jobs=[];total=0
    for index,(name,g) in enumerate(groups.items(),1):
        ident=name.split('_')[0];length=g[0][0]
        if g[-1][1]>=length:raise ValueError('Last annotation starts after the clip ends in '+name)
        sources=[p for p in (root/'Recordings').glob('*') if p.stem.split('_')[0].upper()==ident and p.suffix.lower() in ('.mp4','.mov','.m4v','.webm')]
        if len(sources)>1:raise ValueError('Multiple recordings for '+ident)
        source=sources[0] if sources else root/'Clean'/name
        h=920 if sources and ident not in ('03A','03B') else 1080
        args=['-i',source]
        filters=[f'[0:v]setpts=PTS-STARTPTS,fps=24,scale=1920:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=1920:1080:(ow-iw)/2:({h}-ih)/2:color=0x061A3B,setsar=1,tpad=stop_mode=clone:stop_duration={length/24}[v0]']
        for j,row in enumerate(g):
            png=out/'Banners'/f'{ident}_{j+1}.png'
            overlay(ident,row).save(png)
            args+=['-i',png]
            end=length if j==len(g)-1 else row[2]
            filters.append(f"[v{j}][{j+1}:v]overlay=0:0:enable='between(n,{row[1]},{end-1})'[v{j+1}]")
        path=f'Clips/{index:02}_{ident}.mp4'
        jobs.append((path,args+['-filter_complex',';'.join(filters),'-map',f'[v{len(g)}]','-an','-frames:v',length,'-c:v','libx264','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',path]))
        total+=length
    for path,args in jobs:
        print(path,flush=True);run(args)
    (out/'playlist.txt').write_text(''.join("file '"+path+"'\n" for path,_ in jobs))
    run(['-f','concat','-safe','1','-i','playlist.txt','-c','copy','-movflags','+faststart','AID_Demo.mp4'])
    print(f'Saved {total/24:.2f} seconds to',out/'AID_Demo.mp4')
if __name__=='__main__':
    try:main()
    except Exception as e:sys.exit('Render stopped. '+str(e))
