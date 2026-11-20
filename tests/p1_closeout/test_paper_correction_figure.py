def test_correction_plot_uses_matched_continuation_arm(tmp_path, monkeypatch):
    from research.p1_closeout import paper
    import matplotlib.axes
    recorded_bars=[];recorded_lines=[];labels=[]
    old_bar=matplotlib.axes.Axes.bar;old_plot=matplotlib.axes.Axes.plot;old_ticks=matplotlib.axes.Axes.set_xticks
    def bar(self,x,height,*args,**kwargs):
        recorded_bars.append(list(height));return old_bar(self,x,height,*args,**kwargs)
    def plot(self,x,y,*args,**kwargs):
        recorded_lines.append(list(y));return old_plot(self,x,y,*args,**kwargs)
    def ticks(self,*args,**kwargs):
        if len(args)>1:labels.extend(args[1])
        return old_ticks(self,*args,**kwargs)
    monkeypatch.setattr(matplotlib.axes.Axes,'bar',bar)
    monkeypatch.setattr(matplotlib.axes.Axes,'plot',plot)
    monkeypatch.setattr(matplotlib.axes.Axes,'set_xticks',ticks)
    paper.figures(tmp_path,None,{})
    assert [3.4794,1.1858] in recorded_bars
    assert [50,50] in recorded_lines
    assert 'Teacher-only continuation' in labels
    assert 'Original FTE' not in labels
