"""Training-only residual generator; exported inference artifact is raw KV only."""
import torch


class ResidualKVGenerator(torch.nn.Module):
    def __init__(self,pairs,seed,latent=32,hidden=128):
        super().__init__();self.keys=torch.nn.ModuleList();self.values=torch.nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for i,pair in enumerate(pairs):
                heads,slots,dim=pair['key'].shape
                assert slots==1
                self.register_buffer(f'z{i}',torch.randn(heads,latent))
                for kind,networks in [('key',self.keys),('value',self.values)]:
                    self.register_buffer(f'initial_{kind}{i}',pair[kind].detach().cpu().clone())
                    net=torch.nn.Sequential(torch.nn.Linear(latent,hidden),torch.nn.Tanh(),torch.nn.Linear(hidden,dim))
                    torch.nn.init.zeros_(net[-1].weight);torch.nn.init.zeros_(net[-1].bias)
                    networks.append(net)

    def pairs(self):
        return [{'key':getattr(self,f'initial_key{i}')+self.keys[i](getattr(self,f'z{i}'))[:,None],
                 'value':getattr(self,f'initial_value{i}')+self.values[i](getattr(self,f'z{i}'))[:,None]}
                for i in range(len(self.keys))]

    def bind(self,model):
        for layer,pair in zip(model.gpt_neox.layers,self.pairs()):
            for name,key in [('virtual_keys','key'),('virtual_values','value')]:
                if name in layer.attention._parameters:del layer.attention._parameters[name]
                setattr(layer.attention,name,pair[key])


def materialize(model):
    return {f'gpt_neox.layers.{i}.attention.virtual_{plural}':getattr(layer.attention,'virtual_'+plural).detach().cpu().clone()
            for i,layer in enumerate(model.gpt_neox.layers) for plural in ['keys','values']}
