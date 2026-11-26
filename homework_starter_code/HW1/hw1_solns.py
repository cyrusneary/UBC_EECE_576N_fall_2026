from gridworld_code import GridworldMDP

import numpy as np

mdp = GridworldMDP(
        height=4,
        width=5,
        init=(3, 0),
        goal=(0, 4),
        sink=(3, 4),
        wall=(1, 2),
        reward_goal=+1.0,
        reward_sink=-1.0,
        step_cost=-0.1,
        slip_p=0.3,  # 30% chance to slip
    )

pi_uniform = np.ones((mdp.nS, mdp.nA), dtype=float) / mdp.nA

####### Policy iteration question
def bellman_operator(mdp, policy, V):
    """Compute the Bellman operator for a given policy and value function"""
    new_V = np.zeros(mdp.nS)
    for s in range(mdp.nS):
        for a in range(mdp.nA):
            out = mdp.P(s, a)
            for transition in out:
                new_V[s] += policy[s, a] * (transition.reward + mdp.discount * V[transition.next_state]) * transition.prob
    return new_V

def policy_iteration(mdp, policy):
    """Execute policy evaluation iteratively"""
    V = np.zeros(mdp.nS)
    while True:
        V_prev = V.copy()
        V = bellman_operator(mdp, policy, V_prev)
        if np.max(np.abs(V - V_prev)) < 1e-6:
            break
    return V

# Visualize the value of a uniform random policy
V = policy_iteration(mdp, pi_uniform)
mdp.plot_values(V, annotate=True)

####### Value iteration question

def optimal_bellman_operator(mdp, V):
    new_V = np.zeros_like(V)
    for s in range(mdp.nS):
        q_values = np.zeros(mdp.nA)
        for a in range(mdp.nA):
            q_values[a] = mdp._reward_sa(s, a) + mdp.discount * sum(
                mdp.transition_probabilities(s, a).get(s_next, 0.0) * V[s_next]
                for s_next in range(mdp.nS)
            )
        new_V[s] = np.max(q_values)
    return new_V

def value_iteration(mdp, max_iter=1000, tol=1e-6):
    V = np.zeros(mdp.nS)
    for i in range(max_iter):
        new_V = optimal_bellman_operator(mdp, V)
        if np.max(np.abs(new_V - V)) < tol:
            print(f"Converged after {i+1} iterations.")
            break
        V = new_V
    return V, i


V = np.zeros(mdp.nS)
V, i = value_iteration(mdp, tol=0.1)
mdp.plot_values(V, annotate=True)