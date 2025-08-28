# dbf_optimal_path.py
# DBF flight path planner: finds fastest obstacle-free route using A*

import math, heapq
import numpy as np
import matplotlib.pyplot as plt

# ------------ Setup ------------
W, H = 70, 50              # Grid size
start, goal = (4, 4), (64, 44)   # Flight from A → B

# Obstacles (rectangles: x0,y0,x1,y1)
obstacles = [
    (10,10,30,15), (12,25,18,40),
    (22,28,45,32), (55,5,60,45),
    (35,38,52,42),
]

# ------------ Helpers ------------
def in_bounds(x,y): return 0 <= x < W and 0 <= y < H
def safe(x,y): return all(not (ox0<=x<=ox1 and oy0<=y<=oy1) for ox0,oy0,ox1,oy1 in obstacles)
def heuristic(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])   # straight-line estimate

moves = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]  # 8 directions

# ------------ A* Planner ------------
def astar(start,goal):
    frontier=[(0,start)]
    came={start:None}; cost={start:0}
    while frontier:
        _,cur=heapq.heappop(frontier)
        if cur==goal: break
        for dx,dy in moves:
            nxt=(cur[0]+dx,cur[1]+dy)
            if not in_bounds(*nxt) or not safe(*nxt): continue
            new=cost[cur]+math.hypot(dx,dy)
            if nxt not in cost or new<cost[nxt]:
                cost[nxt]=new
                heapq.heappush(frontier,(new+heuristic(nxt,goal),nxt))
                came[nxt]=cur
    # reconstruct best path
    path=[]; node=goal
    while node: path.append(node); node=came.get(node)
    return path[::-1], cost[goal]

# ------------ Run & Plot ------------
path, dist = astar(start,goal)
print(f"Optimal Flight Path Found: {len(path)} waypoints | Total Distance = {dist:.2f} units")

# Plot world
grid=np.zeros((H,W))
for ox0,oy0,ox1,oy1 in obstacles:
    grid[oy0:oy1+1, ox0:ox1+1] = 1

plt.imshow(grid,origin='lower',extent=[0,W,0,H],cmap='gray_r',alpha=0.6)
plt.plot([x+0.5 for x,y in path],[y+0.5 for x,y in path],'b-',lw=2,label="Optimal Path")
plt.scatter(start[0]+0.5,start[1]+0.5,c='g',s=70,label="Start (A)")
plt.scatter(goal[0]+0.5,goal[1]+0.5,c='r',s=70,marker="*",label="Goal (B)")
plt.legend(); plt.title("DBF Fastest Flight Path (A*)")
plt.show()
