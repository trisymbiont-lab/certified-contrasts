"""Print-scale vector diagrams of the implemented model, with no fit implied."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from figure_style import style, save, BLUE, ORANGE, PURPLE, INK, GRAY
style()

def sheet(height):
    fig,ax=plt.subplots(figsize=(5.5,height))
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
    ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
    return fig,ax

def arrow(ax,a,b,color=GRAY):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,color=color,lw=.8))

def heading(ax,x,text):ax.text(x,96,text,weight='bold',va='top',fontsize=9.5)

fig,ax=sheet(1.70)
heading(ax,0,'1  Select literals')
heading(ax,31,'2  Weighted AND clauses')
heading(ax,83,'3  OR head')
for j,label in enumerate([r'$x_1$',r'$x_2$',r'$x_3$',r'$t$']):
    ax.text(5+j*6,78,label,ha='center',fontsize=9)
signs=[['','+','','+'],['-','','','-'],['','+','-','']]
terms=[r'$h_1=[1-r_{12}(1-x_2)-r_{1t}(1-t)]_0^1$',
       r'$h_2=[1-r_{21}x_1-r_{2t}t]_0^1$',
       r'$h_3=[1-r_{32}(1-x_2)-r_{33}x_3]_0^1$']
for i,row in enumerate(signs):
    y=61-i*20
    ax.text(0,y,str(i+1),va='center',color=INK,fontsize=8.5)
    for j,sgn in enumerate(row):
        x=2+j*6
        color=ORANGE if j==3 else BLUE
        ax.add_patch(Rectangle((x,y-6),5.5,12,facecolor=color if sgn else '#EEEEEE',edgecolor='white',lw=.7))
        if sgn:ax.text(x+2.75,y,'$'+sgn+'$',ha='center',va='center',color='white',weight='bold',fontsize=10)
    arrow(ax,(26.5,y),(30,y))
    equation=ax.text(31,y,terms[i],va='center',fontsize=9)
    fig.canvas.draw()
    right=ax.transData.inverted().transform(equation.get_window_extent().corners()[-1])[0]
    arrow(ax,(right+2,y),(81,41))
ax.text(90,44,r'$f_\theta(u)=\left[\sum_c\gamma_c h_c\right]_0^1$',ha='center',fontsize=9)
ax.text(90,25,r'$\gamma_c\geq0$',ha='center',fontsize=9)
ax.text(0,0,r'$C=3,\ K=2$ shown',fontsize=8,color=GRAY)
ax.text(31,0,r'$r_{cj}=|w_{cj}|$; sign selects $x_j$ or $1-x_j$',fontsize=8,color=GRAY)
save(fig,'fig_model_dnf')

fig,ax=sheet(1.98)
heading(ax,0,'A  Logic-S: shared parameters')
heading(ax,52,'B  Logic-T: separate parameters')
ax.plot([49,49],[8,96],color='#D0D0D0',lw=.7)
for offset in (0,52):
    for y,t in ((64,0),(36,1)):
        inp=r'$(x,%d)$'%t if offset==0 else r'$x$'
        network=r'$f_\theta$' if offset==0 else r'$f_{\theta_%d}$'%t
        ax.text(offset+2,y,inp,va='center',fontsize=11)
        arrow(ax,(offset+11,y),(offset+18,y))
        ax.add_patch(Rectangle((offset+19,y-8),12,16,fc='#F6F6F6',ec=BLUE,lw=.8))
        ax.text(offset+25,y,network,va='center',ha='center',fontsize=11)
        arrow(ax,(offset+32,y),(offset+36,y))
        ax.text(offset+37,y,r'$\hat\mu_%d(x)$'%t,va='center',fontsize=10)
ax.text(0,12,'Both evaluations share one fitted circuit.',fontsize=8)
ax.text(52,12,'Each circuit is fitted within its arm.',fontsize=8)
save(fig,'fig_model_arms')

fig,ax=sheet(1.86)
heading(ax,0,'Single-fit benchmark: data roles')
widths=[50,15,15,10,10];labels=['Train','Validate','Discover','Accept','Test']
colors=[BLUE,BLUE,ORANGE,ORANGE,GRAY]
x=0
for w,label,color in zip(widths,labels,colors):
    ax.add_patch(Rectangle((x,66),w,20,fc=color,ec='white',lw=1))
    ax.text(x+w/2,76,f'{label}\n{w}%',ha='center',va='center',color='white',fontsize=8.5)
    x+=w
rows=[('Base fit','Factual loss; validation selects checkpoint.'),
      ('Symbolic discovery','Within-arm residual screen; greedy dictionary search.'),
      ('Acceptance','Held-out factual gain and complexity criteria.'),
      ('Deployment',r'$\hat\tau=\hat\tau_b+a_{\rm acc}(b_t+z^\top b_{tz})$; test rows remain untouched.')]
for i,(name,detail) in enumerate(rows):
    y=53-i*15
    ax.text(0,y,name,weight='bold',va='center',fontsize=8.5)
    ax.text(28,y,detail,va='center',fontsize=8.5)
save(fig,'fig_model_pipeline')

fig,ax=sheet(1.72)
heading(ax,0,'Additive correction')
heading(ax,52,'Predicate insertion and refit')
ax.plot([49,49],[5,96],color='#D0D0D0',lw=.7)
ax.text(0,69,r'$\hat\mu_t(x)+c(x,t)$',fontsize=12)
ax.text(0,47,'Keep fitted base parameters.',fontsize=9)
ax.text(0,31,'Add explicit outcome correction.',fontsize=9)
ax.text(0,15,'Contrast retains treatment coefficients.',fontsize=8.5)
ax.text(52,69,r'$(x,t,\widetilde z_t(x))\ \longrightarrow\ f_{\theta^{\prime}}$',fontsize=11)
ax.text(52,47,'Scale terms and encode arm-specific inputs.',fontsize=9)
ax.text(52,31,'Require invented literals in a new fit.',fontsize=9)
ax.text(52,15,'Recheck factual loss before deployment.',fontsize=8.5)
save(fig,'fig_model_deployment')
