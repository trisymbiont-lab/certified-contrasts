"""Regenerate the stroke figures from saved predictions; no model fitting."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from figure_style import style, clean, title, save, BLUE, ORANGE, PURPLE, GRAY

ROOT=Path(__file__).resolve().parents[2]

def main():
    style()
    with np.load(ROOT/'results/sandercock-final-centered-logic-s-v1/predictions.npz') as p:
        benefit=100*(p['base_mu0']-p['base_mu1'])
    with np.load(ROOT/'results/sandercock-patient-logic-review/base_saturation.npz') as p:
        preclip_control=100*np.asarray(p['preclip_control'],dtype=float)
        preclip_benefit=100*np.asarray(p['preclip_benefit'],dtype=float)
    oof=json.loads((ROOT/'paper/sandercock_oof_multiseed.json').read_text())
    cert=json.loads((ROOT/'paper/sandercock_final_certificate.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(5.5,3.75))
    fig.subplots_adjust(left=.105,right=.985,bottom=.12,top=.93,wspace=.48,hspace=.90)
    a,b,c,d=axes.flat
    q=np.linspace(0,100,len(benefit))
    a.plot(q,np.sort(benefit),color=BLUE,lw=1.6)
    a.axhline(0,color=GRAY,lw=.6)
    observed_arr=100*oof['randomized_full_cohort_arr']
    a.axhline(observed_arr,color=ORANGE,lw=.9,ls='--')
    a.text(.03,.84,f'Observed ARR {observed_arr:.2f}',transform=a.transAxes,color=ORANGE,fontsize=8)
    a.text(.03,.12,f'Base mean {benefit.mean():.2f}',transform=a.transAxes,color=BLUE,fontsize=8)
    a.set(xlim=(0,102),ylim=(-.12,2.15),xticks=[0,25,50,75,100],
          xlabel='Patient benefit percentile',ylabel='Predicted ARR (points)')
    title(a,'A  Estimated benefit')
    b.scatter(preclip_control,benefit,s=5,color=BLUE,alpha=.12,edgecolors='none')
    order=np.argsort(preclip_control)
    b.plot(preclip_control[order],benefit[order],color=BLUE,lw=1.2)
    b.axvline(100,color=ORANGE,lw=.8,ls='--')
    b.axhline(preclip_benefit.mean(),color=GRAY,lw=.7,ls=':')
    b.text(.04,.87,f'Pre-clamp ARR {preclip_benefit.mean():.2f}',transform=b.transAxes,fontsize=8)
    b.text(.52,.12,'Outcome ceiling',transform=b.transAxes,color=ORANGE,fontsize=8)
    b.set(xlim=(18,145),ylim=(-.12,2.15),
          xlabel='Control score before clamp (%)',ylabel='Displayed ARR (points)')
    title(b,'B  Output saturation')
    colors=(BLUE,ORANGE,PURPLE)
    names=('Logic-S','Restricted SR','S-RF')
    markers=('o','s','^')
    for j,(key,name,color) in enumerate(zip(('logic_base','restricted_sr','s_random_forest'),names,colors)):
        rows=oof['models'][key]['consensus']['tertiles']
        x=np.arange(3)+(j-1)*.22
        obs=100*np.array([r['observed_randomized_arr'] for r in rows])
        ci=100*np.array([r['bootstrap_ci95'] for r in rows]).T
        pred=100*np.array([r['mean_predicted_arr'] for r in rows])
        c.errorbar(x,obs,yerr=np.vstack([obs-ci[0],ci[1]-obs]),fmt=markers[j],ms=3.5,
                   color=color,capsize=2,lw=.9,label=('SR' if key=='restricted_sr' else name))
        c.plot(x,pred,'D',mfc='white',mec=color,ms=4)
    c.axhline(0,color=GRAY,lw=.6)
    c.set(xticks=[0,1,2],xticklabels=['Low','Middle','High'],
          xlabel='Predicted-benefit third',ylabel='ARR (points)',ylim=(-8,13))
    c.legend(frameon=False,loc='lower left',ncol=3,fontsize=8,
             columnspacing=.6,handletextpad=.25,bbox_to_anchor=(-.02,1.02),
             borderaxespad=0,borderpad=0)
    title(c,'C  Randomized outcome check',pad=20)
    counts=[cert['compiled_nodes'],cert['logical_nodes'],cert['contrast_nodes']]
    d.barh([2,1,0],counts,color=['#C4C4C4','#747474',BLUE],height=.45)
    d.set(yticks=[2,1,0],yticklabels=['Compiled','Rewritten','Contrast'],
          xlim=(0,90),ylim=(-.65,2.6),xlabel='Distinct base-graph nodes')
    for y,n in zip([2,1,0],counts):d.text(n+2,y,str(n),va='center',fontsize=8)
    d.text(.02,.95,'Zero certified contrast error',transform=d.transAxes,fontsize=8)
    title(d,'D  Certified explanation',pad=20)
    for ax in (a,b,c):clean(ax)
    d.spines[['left','top','right']].set_visible(False)
    d.tick_params(axis='y',length=0)
    save(fig,'fig_sandercock_case')
    render_oof(oof)

def render_oof(oof):
    style()
    names=('Logic-S','Restricted SR','S-RF')
    colors=(BLUE,ORANGE,PURPLE)
    fig,axs=plt.subplots(1,3,figsize=(5.5,2.05),sharey=True)
    fig.subplots_adjust(left=.105,right=.985,bottom=.32,top=.84,wspace=.22)
    for ax,key,name,color in zip(axs,('logic_base','restricted_sr','s_random_forest'),names,colors):
        rows=oof['models'][key]['consensus']['tertiles'];x=np.arange(3)
        obs=100*np.array([r['observed_randomized_arr'] for r in rows])
        ci=100*np.array([r['bootstrap_ci95'] for r in rows]).T
        pred=100*np.array([r['mean_predicted_arr'] for r in rows])
        ax.errorbar(x-.05,obs,yerr=[obs-ci[0],ci[1]-obs],fmt='o',color=color,
                    ms=4,capsize=3,label='Observed')
        ax.plot(x+.05,pred,'D--',mfc='white',mec=color,color=color,lw=.8,ms=4,label='Predicted')
        ax.axhline(100*oof['randomized_full_cohort_arr'],color=GRAY,lw=.7,ls=':')
        ax.set(xticks=x,xticklabels=['Low','Middle','High'],xlabel='Benefit third',xlim=(-.35,2.35))
        title(ax,name);clean(ax)
    axs[0].set_ylabel('ARR (percentage points)')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=8.5,ncol=2,
               loc='lower center',bbox_to_anchor=(.55,-.045))
    save(fig,'fig_sandercock_oof_ranking')

if __name__=='__main__':main()
