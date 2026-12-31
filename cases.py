"""Recreate the local evidence panels and paired height profiles."""
from dataset import dataset
from predict import options
from drive import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import os
args=options()
font=FontProperties(fname=os.environ['CJK_FONT']) if 'CJK_FONT' in os.environ else FontProperties(family='SimHei')
split,read=dataset(args.root,'kitti')
labels=json.loads(Path('annotations.json').read_text())
fig,axes=plt.subplots(2,3,figsize=(13,5.9))
fig.subplots_adjust(left=.008,right=.992,bottom=.015,top=.89,hspace=.29,wspace=.035)
for i,k in enumerate(['um_000048','um_000039']):
    L,R,c,t,m=read(k)
    p=np.int32(labels[k][0]['points'])
    x,y=np.round((p.min(0)+p.max(0))/2).astype(int)
    y=min(y,len(L)-66)
    mask=cv2.fillPoly(np.zeros_like(t,np.uint8),[p],1)>0
    with np.load('cache/kitti/'+k+'.res.npz') as f:
        for j,key in enumerate(['original','semantic','fusion']):
            ax=axes[i,j];img=L[:,:,::-1].copy()
            if j:
                s=f[key]
                hit=mask&(s==1)
                img=cv2.addWeighted(img,.42,RGB[s],.58,0)
                img[hit]=[255,217,0]
                title=['','仅语义','融合后'][j]+f'  ·  误放 {hit.sum()} 像素'
            else:title=['路缘','车身下沿'][i]+'  ·  '+k
            cv2.polylines(img,[p],True,(255,255,255),1)
            ax.imshow(img[y-65:y+65,x-130:x+130]);ax.axis('off')
            ax.set_title(title,fontproperties=font,fontsize=18,color='#173650',pad=6)
        yy=int(p[:,1].mean())
        xx=np.arange(x-130,x+130)
        np.savetxt('scores/kitti/'+k+'_profile.csv',np.c_[xx,xx*0+yy,f['depth'][yy,xx],f['height'][yy,xx],f['semantic'][yy,xx],f['fusion'][yy,xx]],delimiter=',',header='x,y,z_m,height_m,semantic,fusion',comments='')
fig.savefig('scores/kitti/cases.png',bbox_inches='tight',pad_inches=.03,dpi=210)
