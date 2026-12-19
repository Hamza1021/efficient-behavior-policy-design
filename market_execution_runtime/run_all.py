"""Reproduce all four studies and the explicitly labeled auxiliary checks."""
from validation import validate
from experiments import part1,part2,part3,part4
from summarize import build_summaries
from figures import make_figures
if __name__=='__main__':
    validate()
    for runner in [part1,part2,part3,part4]:runner()
    import market_checks
    import floor_sensitivity
    build_summaries()
    make_figures()
    print('Completed all simulations, sensitivity checks and result figures.')
