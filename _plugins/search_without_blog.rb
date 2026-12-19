# al_search lists every collection, so posts_in_search: false still leaves the
# English posts (_en) in the search box. Drop those entries too.
Jekyll::Hooks.register %i[pages documents], :post_render do |item|
  next if item.site.config['posts_in_search'] || item.output.nil?

  item.output = item.output.gsub(/\{\s*id: "en-[^"]*",.*?handler: \(\) => \{.*?\},\s*\},/m, '')
end
