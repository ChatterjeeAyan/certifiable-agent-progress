import pandas as pd
d=pd.read_csv('sim_out/sim1_coverage_raw.csv')
pairs=[('T0','mu_task'),('T_ch','mu_task'),('T_pb','mu_task'),('T_ex','mu_task'),('T_ch','mu_env'),('E0','mu_env'),('E_ch','mu_env'),('E_eb','mu_env'),('PT_kl','d_task'),('PT_eb','d_task'),('PE_kl','d_env'),('PE_eb','d_env'),('G_task','gibbs_task'),('G_env','gibbs_env')]
for c,t in pairs: d[c+'|'+t]=(d[c]<=d[t])
cols=[c+'|'+t for c,t in pairs]
tab=d.groupby(['n','sig_u'])[cols].mean()
tab.to_csv('sim_out/sim1_coverage_table.csv')
pd.set_option('display.width',250)
print(tab.round(3).to_string())
m=d.groupby(['n','sig_u'])[['N','mu_task','mu_env','phat','T_ch','E_ch','E_eb','d_task','PT_kl','PT_eb','PE_eb']].mean()
m.to_csv('sim_out/sim1_means_table.csv'); print(m.round(3).to_string())
