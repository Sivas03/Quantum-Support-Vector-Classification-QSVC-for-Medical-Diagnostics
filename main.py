n=int(input())
def even_sum(n):
    if n<2:
        return 0
    sum1=0
    return int((n/2)*((n/2)+1))
print(even_sum(n))