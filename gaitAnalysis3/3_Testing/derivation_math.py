def deriv(upper, lower, rho):
    # return (2 * upper * rho) - (2 * lower * rho)
    return ((rho * (upper**3)) / 3) - ((rho * (lower**3)) / 3)

def find_inertia(m, l, cm):
    dist = (0.05, 0.06, 0.09, 0.125, 0.17, 0.215, 0.18, 0.12) # mass distribution

    # dist = (1/8, 1/8, 1/8, 1/8, 1/8, 1/8, 1/8, 1/8) # mass distribution
    # dist = (1/2, 1/2)
    n = len(dist)
    rhos = [((n*m)/l) * m_i for m_i in dist] # densities

    sum = 0

    for i in range(1,n+1):
        upper = l*(cm-1+(i/n))
        lower = l*(cm-1+((i-1)/n))
        # print(f'section: {i}')
        # print(lower)
        # print(upper)
        sum += deriv(upper, lower, rhos[i-1])

    return sum

# calculate the moi of a locust with mass m and length l

def main():
    # locust
    m = 1 # mass in grams
    l = 3.6 # length in cm
    com_frac = 0.41 # center of mass percentile

    # yellow crazy ant
    # m = unknown
    # l = unkown
    # com_frac = # unknown

    # firebug
    # m = 0.045 # mass in grams
    # l = 0.9 # length in cm
    # com_frac = 0.5 # center of mass percentile

    # carpenter ant
    # m = 0.0288 # mass in grams
    # l = 1.5 # length in cm
    # com_frac = 0.503 # center of mass percentile

    inertia = find_inertia(m, l, com_frac)
    print(f'moment of inertia: {inertia} cm g^2')

if __name__ == '__main__':
    main()
