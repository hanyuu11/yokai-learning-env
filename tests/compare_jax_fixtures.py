"""Replay fixed explicit deals against unmodified and connectivity-corrected JAX.

Reports differences instead of assuming the original implementation is an oracle.
Replay continues even when upstream masks reject a fixture action: such steps are
counted explicitly, and do not represent legal upstream policy trajectories.
"""
import argparse
import hashlib
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

from compare_jax import load_reference, make_corrected_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from yokai_learning_env import State, make_encoder, Action, ActionType, ActionEncoder
    jax.config.update('jax_platforms', 'cpu')
    classes = dict(zip((9, 16), load_reference(args.reference)))
    cases = json.loads((Path(__file__).parent/'fixtures/rules.json').read_text())['cases']
    report = dict(reference_commit=subprocess.check_output(['git','-C',str(args.reference),'rev-parse','HEAD'], text=True).strip(),
                  python=platform.python_version(), devices=list(map(str,jax.devices())),
                  packages={name: importlib.metadata.version(name) for name in ('jax','jaxlib','flax','chex','gymnasium','numpy')},
                  fixture_sha256=hashlib.sha256((Path(__file__).parent/'fixtures/rules.json').read_bytes()).hexdigest(),
                  reference_dirty=bool(subprocess.check_output(['git','-C',str(args.reference),'status','--porcelain'],text=True).strip()),
                  results=[])
    mapping = dict(observe=ActionType.OBSERVE, move=ActionType.MOVE, reveal=ActionType.REVEAL_HINT,
                   place=ActionType.PLACE_HINT, end=ActionType.END)
    for mode in ('original', 'corrected_connectivity'):
        cache = {}
        for case in cases:
            variant, players = case['variant'], case['players']
            key = jax.random.PRNGKey(42)
            config = variant, players
            if config not in cache:
                cls = classes[variant]
                ref = cls(num_agents=players) if mode == 'original' else make_corrected_reference(cls, num_agents=players)
                views = {(kind, past): type(ref)(num_agents=players, obs_kind=kind, past_colors_revealed=past)
                         for kind in ('graph', 'graph_global', 'graph_featurised', 'image', 'linear')
                         for past in (False, True)}
                cache[config] = ref, views
            ref, views = cache[config]
            _, state = ref.reset(key)
            colors = jnp.asarray(case['colors'], dtype=state.colors.dtype)
            hints = jnp.asarray([[(h >> c) & 1 for c in range(ref.num_colors)] for h in case['hints']], dtype=state.hints.dtype)
            state = state.replace(colors=colors, hints=hints, belief_labels=jnp.stack([colors]*players))
            clustered = sum(ref._is_color_connected(colors, state.neighbors, c) for c in range(ref.num_colors))
            state = state.replace(num_clustered=clustered)
            native = State(variant, players)
            native.reset_deal(case['colors'],case['hints'])
            differences = Counter()
            examples = []
            forced = 0

            def mismatch(category, step, detail):
                differences[category] += 1
                if len(examples) < 12: examples.append(dict(category=category,step=step,detail=detail))

            def check(step):
                if native.current_player != int(jnp.argmax(state.cur_player_idx)) or native.substep != int(state.substep):
                    mismatch('turn',step,'player or substep differs')
                for (kind,past), env in views.items():
                    expected = env.get_obs(state)
                    for player,name in enumerate(ref.agents):
                        actual = make_encoder(kind).encode(native.observe(player,past_colors_revealed=past))
                        for field,value in expected[name].items():
                            if not np.array_equal(actual[field],np.asarray(value)):
                                mismatch('observation',step,f'{kind}, past={past}, player={player}, field={field}')
                if not np.array_equal(ActionEncoder().encode(native.observe())['action_obs'],np.asarray(ref.get_action_obs(state,state.current_active_action))):
                    mismatch('action_observation',step,'last action encoding differs')
                masks = ref.get_legal_moves(state)
                for player,name in enumerate(ref.agents):
                    a=native.observe(player).action_mask; b=np.asarray(masks[name])
                    count=int(np.count_nonzero(a!=b))
                    if count: mismatch('terminal_mask' if native.done else 'legal_mask',step,dict(player=player,count=count,ids=np.flatnonzero(a!=b)[:10].tolist()))
                return masks

            masks=check(0)
            for step,action in enumerate(case['actions'],1):
                kind,index,row,col=action
                action_id=native.encode_action(Action(mapping[kind],index,row,col))
                actor=native.current_player
                if not bool(np.asarray(masks[ref.agents[actor]])[action_id]): forced+=1
                result=native.apply_action(action_id)
                joint=dict.fromkeys(ref.agents,0);joint[ref.agents[actor]]=action_id
                _,state,rewards,dones,info=ref.step_env(key,state,joint)
                expected=(int(rewards[ref.agents[actor]]),bool(dones['__all__']),bool(info['success']),int(info['num_clustered_at_end']))
                actual=(result.reward,result.done,result.success,result.clusters_at_end)
                if actual!=expected: mismatch('reward_or_terminal',step,dict(native=actual,jax=expected))
                dense=float(info['reward_dense'][ref.agents[actor]])
                if not np.isclose(result.dense_reward,dense,rtol=1e-6,atol=1e-6):
                    mismatch('dense_reward',step,dict(native=result.dense_reward,jax=dense))
                masks=check(step)
            record=dict(mode=mode,case=case['name'],transitions=len(case['actions']),upstream_mask_rejected_actions=forced,
                        differences=dict(differences),examples=examples)
            report['results'].append(record)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(mode,case['name'],dict(differences),'forced=',forced,flush=True)
    totals={}
    for mode in ('original','corrected_connectivity'):
        rows=[r for r in report['results'] if r['mode']==mode]
        counts=Counter()
        for r in rows:counts.update(r['differences'])
        totals[mode]=dict(cases=len(rows),transitions=sum(r['transitions'] for r in rows),differences=dict(counts),
                          upstream_mask_rejected_actions=sum(r['upstream_mask_rejected_actions'] for r in rows))
    report['summary']=totals
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(totals,indent=2),flush=True)
    # Terminal masks are a documented difference, retained in the report.
    unexpected={k:v for k,v in totals['corrected_connectivity']['differences'].items() if k!='terminal_mask'}
    return int(bool(unexpected))


if __name__=='__main__':
    raise SystemExit(main())
